# Changelog

All notable changes to `rgsafemath` will be documented in this file.

## [Unreleased]

### Added
- `bounds` describes each precision tier by precision, range, order independence
  and verification. `Ladder` and `next_sound_rung` escalate to a tier that
  improves what was missing. `ErrorBound` pairs a value with an absolute radius,
  and `ErrorBudget::admits` judges it.
- `ContextualBandit` gains `try_from_priors`, `state`, `restore`, `select_fresh`
  and `forget`, with the `BanditState` type.
- `ozaki_moduli_for_condition` plans moduli for an error relative to the result.
- `ReproAcc::try_merge_wire`, `add_scaled` and `enclosure`,
  `ExactTripleAcc::merge_slice` and `enclosure`, and `Sum2::parts`.
- `with_default_fp_env` runs code in the default floating-point environment.

### Fixed
- `EscalationSignal::breaches` refuses infinite and negative reports and applies
  `max_ulp`.
- Long runs of `ReproAcc::merge_slice` normalize their limbs.
- `ErrorBudget` and `EscalationSignal` survive a round trip through JSON.

### Changed
- The entry for 0.29.0 no longer lists `BanditState`, which that release lacks.

## [0.29.0] - 2027-01-02

### Added
- `ContextualBandit<D, K>` in `rgsafemath-core` provides a `no_std` linear
  contextual bandit with masked selection and non-finite input rejection.
- `PrecisionTier`, `ErrorBudget`, `EscalationSignal`, `next_rung`, and
  `ozaki_moduli_for_error` in `rgsafemath-core` provide ordered precision
  rungs with exact dyadic unit roundoffs, monotonic error-budget escalation,
  and certified Ozaki Scheme II modulus count selection.
- `ReproAcc::merge_slice` folds slices of reproducible accumulators into a
  single accumulator independent of partition order.

## [0.28.1] - 2027-01-01

### Fixed
- The `asin_certified` and `acos_certified` scalar and slice kernels now retain
  double-double reduction residuals through the arctangent table and round
  once (`<= 0.501 ULP` across `[-1, 1]`).
  The output bits of `asin_certified`, `acos_certified`, `asinc_certified`,
  `asinc_deriv_certified`, and `subspace_angles_rad` change.

## [0.28.0] - 2027-01-01

### Added
- `SpdFactor::from_lower` and `from_lower_packed` import a Cholesky
  factor from LAPACK or a GPU. They check for finite entries and positive
  pivots. The caller can then verify the residual against the input matrix.
  `abs_product_bound` bounds the 2-norm of `|L| |L^T|`. Rust, C and C++
  expose all three operations.
- `enclosed_kernel_exp_bits` accepts a binary64 storage word and returns
  the rounded exponential as a word when both endpoint roundings agree.
- `paired_coefficients.hpp` generates the 96-bit and 98-bit table
  contributions from 36 weights and 36 short corrections. The coefficients
  occupy 504 and 648 bytes, respectively, apart from plan metadata.
- `round24::AdjacentDot` packs four rounded dots and the two subtractions
  at each dot's finite neighbors into 59 bytes. Use `DeferredDot` for a
  later subtraction at any other entry.
- `wire24.hpp` combines 24-channel subtotals modulo their product in
  23-byte messages. Eight messages pack into 183 bytes. The decoder
  rejects noncanonical fields and rounds once at the shared scale.
- `panel256::Gram` supports `Reader::compact` for products and both
  subtraction rules. A compact or linear default allocates no device
  lookup table until the caller requests a tabulated reader.
- `panel256::OrderedCholesky` uses a fixed panel and substitution order
  on the device, with a choice of separate and fused Gram updates.

### Changed
- `gemv_dot2` with AVX-512 prefetches the rows of a large matrix after a failed
  proof.
  On two Xeon models with 2 MiB of second-level cache, `gemv_dot2` of
  4096 by 1024 entries of both signs takes about `0.85` to `0.95` times as long.
  The bits stay the same.

### Fixed
- A CPU that loses its AMX registers during a matrix product can return
  incorrect sums. Each tile product carries a marker. If the marker changes,
  the library recomputes the affected sums with vector instructions and
  stops using AMX in that process. The AMX implementation in
  `integrations/gpu_ozaki` also checks the marker.
- Interval operations step to the adjacent binary64 value even when the
  caller compiles with Clang and fast math. The lower and upper bounds
  then enclose the exact result for the tested sums and products.
- The covariance kernel checks the input word before reducing its argument.
  Both entry points reject nonfinite inputs and positive subnormals without
  writing to the destination.
- The Gram row check rejects inexact shifts and accounts for nonzero
  residuals below the norm grid, including the smallest subnormal.

## [0.27.1] - 2026-12-31

### Changed
- The inline rounding functions of `rgsafemath.hpp` take the rounding
  instruction of SSE4.1 and of 64-bit Arm.
  These are `floor_inline`, `ceil_inline`, `trunc_inline`, `round_inline` and
  `rint_inline`.
  `round_below_2p52_inline` takes it too, except on AVX-512, where its conversion
  to an integer is faster.
  Every result keeps its bits.
- `LowerCell::fraction_gap` uses one division for both points on processors with
  FMA instructions as well.

### Fixed
- `nearest_period_inline` gives the bits of `rgsafemath::lanes::wrap` when the
  compiler fuses products into sums.
- `two_sum_inline` rounds an argument that is a product of the caller before it
  uses it.
  With FMA instructions GCC could fuse that product into the first sum, and the
  error term did not belong to the sum.
  This also holds in a function with `target("fma")` in a file for plain x86-64.
- Clang with the options of MSVC (`clang-cl`) gets the same guards as other Clang
  builds.
  It got none before.
- `LowerCell`, `squared3` and `norm3` of `rgsafemath_geometry.hpp` give the bits
  of `rgsafemath::lanes` when the compiler fuses products into sums.
  A plain x86-64 build has no FMA instructions, and it does the same work as
  before.
  Files with `RGSAFEMATH_OFFLOAD` store each product in memory instead, on the
  host and on every device.

## [0.27.0] - 2026-12-31

### Changed
- The AVX-512 Integer Fused Multiply-Add (IFMA) `repro_dot` kernel runs a single-pass speculative accumulation with an `O(1)` exponent-span pre-probe, cutting `repro_dot` latency below `dot2` on uniform and staircase inputs while keeping bit-identical sums.
- The `rgsafemath_ucx.h` header adds exponential idle yield backoff in `rgsm_ucx_wait_req` to reduce CPU spin during collective stalls.
- `dot2` with AVX-512 stops a proof early when it cannot hold.
  A block of `2048` products that failed its proof was added twice before.
  On a Xeon, 512 to 4096 products of both signs take about `0.55` to `0.8`
  times as long.
  The bits stay the same.
  `gemv_dot2` and `dot2_rows` gain where the proof of a row fails.

### Fixed
- The AVX-512 IFMA `repro_dot` path resolves exact-zero cancellation to `+0.0` before finalizing the superaccumulator.

## [0.26.0] - 2026-12-31

### Added
- `rgsafemath-algo` adds dense linear assignment.
  `solve_assignment` takes square and rectangular costs.
  `minimum_cost_assignment` takes a square matrix.
  The objective can maximize the total.
  Forbidden pairs, uniqueness, and certificates are optional.
  C11 and Python export `solve_assignment`.
  The guide is `docs/orgmode/howto/assignment.org`.
- The default assignment guard replaces a Kuhn-Munkres matching that
  costs more than successive shortest paths by more than the repair slack.
  The slack uses the largest remaining magnitude.
  Above `1e11` the compared entries are summed exactly.
  `Guard::Preserve` keeps the unguarded walk.
- A shortest-path certificate bounds every other matching, including a
  free row or free column, from the stored duals.
  The threshold is the measured dual violation plus reduced-cost rounding,
  the dual gap of an exchanged free row or column, and the uniqueness slack.
  The check accepts after one pass when every unmatched reduced cost
  clears that margin, and searches only otherwise.
- A Kuhn-Munkres certificate is issued whenever the square separation
  holds.
  Both detail settings report that optimum as unique.
- Frame alignment reports the four Horn eigenpairs
  (`frame_horn_spectrum`), the rotation of a quaternion
  (`frame_quaternion_rotation`), and the eigenpairs of a symmetric block
  of order at most four (`frame_symmetric_eigen`).
- `rgsafemath.hpp` has inline forms of functions in `<cmath>`.
  Rounding: `floor_inline`, `ceil_inline`, `trunc_inline` and `round_inline`.
  Rounding to even is `rint_inline`.
  Remainders: `fmod_inline` and `remainder_inline`.
  Exponents: `ldexp_inline` and `frexp_exponent_inline`.
  They return the same values without a call.
- `rgsafemath_frame_kabsch_rotation` in C and C++ aligns two centered frames.
- `rgsafemath_gemm_plain` in C and C++ is a matrix product in working precision.
  It takes the flags and the steps of `dgemm`.
- `two_prod_split_inline` gives the exact error of a product without FMA.
  `split_inline` splits a repeated factor once.
  Four plain sums have a fixed order.
  They are `dot_fixed`, `sum_plain`, `dot_plain` and `hermitian_plain`.
- The header `rgsafemath_geometry.hpp` has vectors, cells and small matrices.
  It works on the host and in offload code.
- The header `rgsafemath_lanes.hpp` has loops over many points.
  They give distances, wraps, boxes, bins and sort orders.
  Each call takes the widest instructions of the processor.
  The results have the same bits at every width.
- `proves_noise_floor` and `proves_noise_floor_packed` prove a diagonal floor.
  They check `A - diag(d) > 0` in Rust, C11, and C++20.
- `rgsafemath_solve.hpp` adds `compensated_spd_residual_cm`.
  It also adds `rounded_spd_queries_cm` and `rounded_spd_queries_diag_cm`.
  `certify_spd_queries_dual_cm` certifies signed dual-residual contraction.
  Each rounds `q_j^T A^-1 b` to nearest binary64 under a noise floor.
  `VerifiedSystem::refine_queries` exposes the query ledger in `gpu_ozaki`.

### Fixed
- `frame_kabsch_rotation` is accurate when its two largest eigenvalues are close.
  A mirror image and a line of points have such a pair.
  The eigenvalue of a mirror image was off by up to 1 percent.
  Most fits take less time than before, also those of mirror images.
  The last bits of the rotation change.
- A strided DLPack tensor that is too large to copy raises `MemoryError`.
  The failed allocation ended the process before.

### Changed
- `sincospi_certified_slice` takes vector instructions from two numbers on.
- `atan2_certified` and its slice divide less often, with the same bits.
- `angle_rad` and `acute_angle_rad` handle vectors of length 3 in one function.
  The bits stay the same.
- Batches of 3 to 8 squared distances in a straight cell take fewer steps.
  A row forms the steps of far images only when it needs them.
  The bits stay the same.
- The dense matrix product has a kernel for AVX2 and FMA.
  Processors without AVX-512 used the portable loop before.
  The last bits of a product change on such a processor.
- The dense matrix product packs operands above half of the second-level cache.
  The limit was nine eighths of it.
- The DLPack reductions copy a strided tensor row by row and loop over slices.
  The bits stay the same.
  These times are for a thousand and a million elements, against v0.25.0.
  A strided tensor takes about `0.2` to `0.7` times as long.
  A contiguous `float32` tensor takes about `0.2` to `0.85` times as long.
  The exact dot of contiguous 16-bit ones takes `0.7` to `0.9` times as long.

## [0.25.0] - 2026-12-30

### Added
- Exact reductions add `ExactTripleAcc` (6400-bit 3-factor superaccumulator), canonical wire serialization for `ReproAcc`, and AVX-512 Integer Fused Multiply-Add (IFMA) `repro_dot`.
- Matrix multiplication adds Open Compute Project (OCP) 8-bit floating-point (`E4M3` and `E5M2`) Ozaki GEMM, `Binary128` Ozaki-II Chinese Remainder Theorem (CRT) GEMM, plus `SVE2` and IFMA hardware capability probes.
- Matrix solvers add adaptive Ozaki-II Cholesky (`spd_factor_ozaki_adaptive`), certified Schur rank-1 Determinantal Point Process (DPP) greedy maximum a posteriori (MAP) selection (`dpp_greedy_map_certified`), and symmetric matrix exponential and square root (`sym_matrix_exp_certified`, `sym_matrix_sqrt_certified`).
- Spectral solvers add Compact-WY subset eigenvector refinement (`sym_gev_subset_refine_compact_wy`), clustered subspace bounds, and Generalized Singular Value Decomposition (GSVD) bounds (`gsvd_certified_bounds`).
- Graph and M-matrix solvers add triplet Grassmann-Taksar-Heyman (GTH) and Friedkin-Johnsen solvers with certified interval enclosures, High-Relative-Accuracy (HRA) graph-Laplacian effective resistance, and certified Weiszfeld geometric medians.
- Statistics kernels add weighted West-Chan Welford moments, weighted Flyvbjerg-Petersen blocking, Marginal Standard Error Rule (MSER-1) suffix-scatter equilibration, Shannon and Miller-Madow entropy, Pebay covariance, lag-1 autocorrelation, Brier score, and log-loss.
- Special and geometry kernels add `erf_diff_certified`, degree-based trigonometry, triclinic 3-by-3 cell geometry and rank checks, 13 tight interval elementary maps, and C11 scalar inverse trigonometric exports (`rgsafemath_asin_certified`, `rgsafemath_acos_certified`, `rgsafemath_atan_certified`, `rgsafemath_atan2_certified`).
- Array and tensor kernels add certified means, row-wise reductions (`sum2_rows`, `dot2_rows`, `repro_dot_rows`, `blue_norm2_rows`), `sigmoid` and `log_sigmoid` slices, non-contiguous DLPack views, PyTorch dimension reductions and nested transforms, Q112 adaptive rounding with deferred updates and 256-bit CUDA panels, and static C/Fortran interface checks (`scripts/check_c_interfaces.py`).

### Changed
- Vectorized paths tile byte residue products, parallelize `gemv_dot2` across rows, equilibrate eight columns at a time, scan log-sum-exp in vector lanes, accumulate exact half-precision products, and keep exact reference oracles on the stack.

### Fixed
- The `welford_stats` kernel uses a shifted two-pass `ReproAcc` double-double mean and `m2` accumulator so high-offset series retain full double-double variance accuracy.
- The `spd_solve_refine` solver checks forward step size so ill-conditioned systems refine beyond Cholesky backward stability. The `dot2_tuned` span overloads support `-fno-exceptions`, and empty `vmap` batches preserve zero-shaped gradients.

## [0.24.0] - 2026-12-30

### Added
- Exact matrix multiplication adds small-matrix certified and plain-lattice exact GEMM kernels (`exact_gemm`), alongside Intel AMX, ARM `SDOT`/`SMMLA` residue backends, and vectorized 16-bit and 8-bit residue packing.
- Distributed reductions add partial-sum and exact-digit Message Passing Interface (MPI) and Unified Communication X (UCX) collectives (`include/rgsafemath_mpi.h`, `include/rgsafemath_ucx.h`).
- GPU Ozaki-II kernels add HIP directed-rounding wrappers, 8-warp `B` scaling, and odd-shape 8-bit integer (INT8) padding.
- Python bindings modularize PyO3 entry points, add `out=` buffer placement, zero-copy DLPack reductions, free-threaded interpreter support (`gil_used = false`), and strict `.pyi` stub verification.

### Changed
- Scalar fused multiply-add (FMA) fast paths and AArch64 NEON slice dispatch accelerate elementary and reduction slices (`lanes.rs`).
- Reference documentation updates kernel tables, contraction guards, MPI/UCX guides, and binding documentation.

### Fixed
- Centered Chinese Remainder Theorem (CRT) error-radius scaling avoids 128-bit unsigned overflow on wide float-centered intervals, small-GEMM SIMD row bounds stay within panel limits, `Binary128` routines guard MXCSR state, and `separate_neon` carries `#[target_feature(enable = "neon")]` for lane inlining.

## [0.23.0] - 2026-12-30

### Added
- Reproducible summation adds windowed and exponent-bucketed paths (`repro.rs`) alongside exact tie-neighborhood summation checks.
- Statistical distributions vectorize incomplete gamma and beta tail quadrature, lower-tail power series, and 8-step gamma recurrences, with recorded quadrature certification rules (`scripts/certify/`).
- Public header suites verify standalone C and C++ compilation across language standards (`scripts/headers_alone_test.sh`), cross-compiler double-double digest parity (`scripts/header_bits_test.sh`), direct Multiple Precision Floating-Point Reliable (MPFR) subnormal `exp` and `expm1` boundary tests, and floating-point environment invariance across all rounding modes.
- The C application binary interface (ABI) centralizes buffer validation with guard-page and header-export checks.

### Fixed
- Exact kernels, `Binary128` arithmetic, interval enclosures, and brain floating-point 16-bit (`bf16`) conversions enter the default IEEE-754 environment without altering caller rounding modes or exception flags.
- `Binary128` arithmetic vectorizes 64-bit word slices, rounds single results from exact integers, and handles subnormal addends cleanly.
- Incomplete beta evaluation avoids reciprocal overflow on subnormal inputs (`ln_beta`), and vectorized exponential and logarithm helpers preserve small intermediate products.
- Header definitions add a dedicated tag for `Sum2`, compile-time accumulator size assertions for Message Passing Interface (MPI) helpers, matching Enzyme vector-rule signatures, and C++11, no-exceptions, and fast-math bit parity.

## [0.22.0] - 2026-12-30

### Added
- The `Binary128` type adds directed rounding (`add_down`, `add_up`, `sub_down`, `sub_up`, `mul_down`, `mul_up`, `div_down`, `div_up`, `sqrt_down`, `sqrt_up`, `fma_down`, `fma_up`). The `exp_certified` and `ln_certified` functions add 128-bit Ziv refinement. Both `Interval::exp` and `Interval::ln` tighten to 1 unit in the last place (ULP), checked against directed Multiple Precision Floating-Point Reliable (MPFR) oracles across 112,589 `log` and 598,924 `exp` cases.
- Adaptive Ozaki-II matrix multiplication adds scale-invariant L2-norm shift selection and Grade-B modulus planning. The CUDA Ozaki-II 8-bit integer (INT8) kernel adds directed rounding modes.
- Symmetric positive-definite checks verify compensated `Dot2` residuals (`O(sqrt(n) u)`) in `proves_positive_definite` and `proves_positive_definite_packed`. Triangular routines add zero-copy transposed solves.
- Certification suites add published hard-case tables, exact rounding checks, and special-value tables (`tests/special_values.rs`, `tests/certified_hard_cases.rs`, `scripts/certify/hard_case_oracles.py`, `scripts/certify/exp_oracle.py`).

### Fixed
- Close-rounding Gaussian tails (`erf_certified`, `erfc_certified`, `erfcx_certified`) use a tighter derived `erfcx` rational quotient across scalar and vector widths. Both `erf_series` and `erfc_close` stay inline for lane dispatch.
- Elementary and special functions quiet signaling NaN inputs. The `log_add_exp_certified` function normalizes signed zeros, `robust_complex_div` handles infinite complex quotients, and `SpdFactor::lower_packed` drops a production `.expect()` call.

## [0.21.0] - 2026-12-30

### Added
- Lower-triangular row-major packed Cholesky factorization (`factor_packed`, `border_packed`), rank-`b` bordering with bit-exact rollback on non-positive pivots, and compensated `Dot2` packed triangular solves (`trsm_packed_dot2`, `trsm_t_packed_dot2`) across Rust (`rgsafemath-core`), C11 (`rgsafemath-capi`, `rgsafemath_spd_packed_*`), C++20 (`include/rgsafemath.hpp`), and CUDA (`cuda/rgsafemath_packed_spd.cuh`).

## [0.20.7] - 2026-12-30

### Added
- `Interval::ln` and `Interval::exp` enclose both endpoints with directed arithmetic and explicit bounds on the series tails. The MPFR verifier checks underflow, overflow and range reduction across CPU builds.

## [0.20.6] - 2026-12-30

### Fixed
- Run the archive helpers with Meson's own Python. CMake checks at configure time that its interpreter can read the scripts.

### Added
- Install the training product declarations and the exact Gram column kernel. A host can now finish a filtered product or evaluate it in full with the same rounding and ownership of symmetric entries. Packed rows use the certified dot product with exact fallback.

## [0.20.5] - 2026-12-30

### Fixed
- Run the narrow Gram regression on the single-thread WebAssembly module and on a real 2-mebibyte Emscripten worker. Compare exact sums and dot products across worker counts.

## [0.20.4] - 2026-12-30

### Fixed
- Isolated per-variant lane calls in `crates/rgsafemath-core/src/exact/certified/narrow.rs` and marked fallback and AArch64 packed dispatch helpers `#[inline(never)]` in `crates/rgsafemath-core/src/lanes/packed.rs` so unoptimized debug builds keep narrow certified single instruction, multiple data (SIMD) frames within a 2-mebibyte default test thread stack, with a regression test in `crates/rgsafemath-core/src/ozaki.rs`.
- Guarded `rayon::ThreadPoolBuilder` tests, `fork` tests, and host-only parallel helpers behind `not(target_arch = "wasm32")` so `rgsafemath-core` tests build for `wasm32-unknown-emscripten` under feature `par`, and routed pthread commands in `scripts/wasm_surfaces.sh` through `run_logged` to report diagnostics and preserve exit codes.

## [0.20.3] - 2026-12-29

### Fixed
- Guarded directed rounding-mode checks (`FE_UPWARD`, `FE_DOWNWARD`, `FE_TOWARDZERO`) in `tests/c_abi_test.c` on WebAssembly targets, which support only `FE_TONEAREST`.
- Printed failing subprocess logs in `scripts/wasm_surfaces.sh`, and replaced `reshape` and `transpose` intrinsics in `fortran/src/rgsafemath.f90` with explicit loops for LFortran WebAssembly compatibility.

## [0.20.2] - 2026-12-29

### Fixed
- Replaced `f64::mul_add` calls in the AArch64 single instruction, multiple data (SIMD) tail paths (`crates/rgsafemath-core/src/eft.rs`) with `vfmaq_f64` so `rgsafemath-core` builds under `--no-default-features` on AArch64 targets, and cleared AArch64 Clippy lints in `eft.rs`, `lanes/packed.rs`, and `binary128/simd_neon.rs`.
- Added `log2_certified` and `log10_certified` to `scripts/pyodide_entries.py` so the Pyodide wheel check covers every symbol exported by `rgsafemath`.

## [0.20.1] - 2026-12-29

### Changed
- The `Binary128Interval` type exposes standard `core::ops::{Add, Sub, Mul, Div, Neg}` trait implementations in `rgsafemath-core`.
- The `ResidualDims` struct groups row and column dimensions for outward column-major residual bounds, keeping the public Rust signature within four arguments.

### Fixed
- Added `all_equal` to the AArch64 vector (`V64x2`) lane implementation (`crates/rgsafemath-core/src/lanes.rs`) using IEEE-754 ordered comparisons so AArch64 wheels and C libraries compile cleanly.
- Stored `MAX_INNER_DIM` as `u64` in `crates/rgsafemath-core/src/residual_bounds.rs` so 32-bit `wasm32` and Pyodide builds no longer overflow `usize` during constant evaluation.
- Aligned the C++20 short plain single instruction, multiple data (SIMD) reduction path (`include/rgsafemath.hpp`) for `8 <= n <= 32` with the four-block eight-lane pairwise tree and `2^-800` lower window bound in `rgsafemath-core`, preventing contraction drift under `-ffp-contract=fast`.
- Reflowed Org documentation under `docs/orgmode/` to pass `snapper --check`.

## [0.20.0] - 2026-12-29

### Added
- The `rgsafemath_exp.h` header adds `rgsafemath_exp_array`, returning the exponential of each array element with the exact bits of `rgsafemath_exp_scalar`. Processors with Advanced Vector Extensions 2 (AVX2) and fused multiply-add (FMA) evaluate four values per vector step.
- The same header adds `rgsafemath_fma_scalar`, computing `a * b + c` with a single rounding on every processor.
- Rust (`rgsafemath-core`), C11 (`rgsafemath-capi`), and Fortran add certified numerical enclosures. They cover scalar division cutoffs and 3D affine norm-squared comparisons, exact weighted dot products, and outward `Binary128Interval` arithmetic with `erfcx` moment enclosures. They also add third-order log-determinant moment bounds and outward matrix residual bounds (`row_abs_upper_colmajor`, `fma_residual_bound_colmajor`, and `inverse_residual_bound`).
- The `ozaki` module adds certified integer recovery plans, and `integrations/gpridge` adds covariance and kernel exponential enclosures along with certified Gram filtering and WebAssembly or GPU training-product kernels.
- The `rgsafemath-blas` crate adds a deterministic C Basic Linear Algebra Subprograms (CBLAS) and FlexiBLAS drop-in tier. Core adds zero-allocation single instruction, multiple data (SIMD) Grassmann-Taksar-Heyman (GTH) and symmetric conductance `LDL^T` solvers, array of structures of arrays (AoSoA) batched `trsm_dot2` kernels, and device-resident CUDA batched and cuBLAS double-precision matrix multiply-accumulate (DMMA) GTH kernels.
- Four-lane SIMD traits gain joined loads and partial or streaming stores. They also add elementwise minimum and truncation alongside lane comparisons.

### Changed
- The scalar exponential `rgsafemath_exp_scalar` executes hardware FMA whenever the processor supports it, including generic x86-64 builds. Processors without FMA execute the header's software implementation instead of the C library `fma` symbol, preserving every output bit.
- Distance kernels process four rows per iteration. Register-resident tiles evaluate general matrix multiplication (GEMM), scale sums by norms, and share narrow column strips across lanes. Compensated products reuse the certified kernel. Ozaki Scheme II multiplies 16-bit integer pairs for exact Gram matrices.
- Short parallel loops dispatch work across awake threads through an atomic counter and terminate cleanly inside forked children. Cache detection now probes L1 size without requiring `libhwloc`.
- GPU exact accumulators switch to 53-bit digits backed by a dedicated scratch pool for sums and dot products.

### Fixed
- Aligned the Google Highway `exp` kernel (`integrations/highway/rgsafemath_highway.cc`) and `tests/exp_header_test.c` digest with the degree-7 midpoint-refined `exp_certified` kernel.
- Preserved plain dot products across extreme-exponent and subnormal factors, rejected overflowing product dimensions, and guarded empty-product estimates and wrap-around pointers. Restricted the AVX-512F binary128 path to AVX-512F instructions only and eliminated production `.unwrap()` and `.expect()` calls across `rgsafemath-core`.
- Fixed Heterogeneous-compute Interface for Portability (HIP) benchmark summation for infinities and subnormal inputs, restricted threaded Ozaki sums to the `par` feature, enforced `strict=True` in `tests/python/test_jax_ops.py`, and refreshed platform-independent `statistics.tsv` oracles.

## [0.19.0] - 2026-12-29

### Added
- **Logarithms to the bases 2 and 10 (`elem`):**
  - `log2_certified` and `log10_certified` cover every binary64 number, with a largest error of `0.501 ULP`. A power of the base has its exact logarithm.
- **Incomplete gamma function (`statistics`):**
  - `gamma_inc_certified` returns both tails of the regularized incomplete gamma function, each within `0.502 ULP`, for a parameter up to `2^900`. They are the tails of the gamma, chi-squared, and Poisson distributions.
- **Quantile of the beta distribution (`statistics`):**
  - `beta_quantile_certified` inverts `beta_inc_certified`. It takes a probability and its complement and returns `x` and `1 - x`, each within `0.501 ULP`, for parameters up to `2^900`.
- **Compensated sum of an iterator (`eft`):**
  - `Sum2` implements `FromIterator<f64>` and `Extend<f64>`. `values.collect::<Sum2>().value()` has the bits of `sum2_seq`.
- **C, C++, Fortran, and Python:**
  - C has both logarithms, `gamma_inc_certified` and `beta_quantile_certified` with the prefix `rgsafemath_`, and C++ in the namespace `rgsafemath`. Fortran and Python have both logarithms.
- **Searches and reference values (`scripts/certify`):**
  - `sweep_hard_cases.c` covers both logarithms with 16 intervals, and `sweep_statistics.c` the incomplete gamma function with 10 boxes and the beta quantile with 16. `statistics_oracles.py` has reference values for both.

### Changed
- `exact_gemm` with the automatic backend and `gemm_exact_residual` compute most outputs with about twice the working precision, certifying residuals, ties and products with zeros while keeping every output bit identical.
- The backends `output_lattice_crt` and `output_lattice_sparse_low_byte` work with the residues for sixteen moduli at a time and on all threads; a 128-bit fraction decides rounding for almost every output with identical bits.
- `BayesianDispatcher` starts from the same expected times on every CPU and skips the operand scan when a sample shows certificates are fastest.
- The slices of `erf`, `erfc`, `atan`, `asin` and `acos` take two vectors at a time, with identical bits and half the compile memory for the C library.
- `ln_beta_certified`, `beta_inc_certified`, `student_t_sf_certified`, `student_t_cdf_certified`, and `student_t_quantile_certified` are compiled once instead of inlined at every call site, keeping every bit unchanged.
- `SpdFactor` and `proves_positive_definite` factor and solve lower triangles in strips of eight rows across threads, preserving every output bit.
- `eig_cert` compares a matrix with its transpose in tiles to bound skew symmetry.

### Deprecated
- `BayesianDispatcher::from_topology` is the same as `BayesianDispatcher::new`, because the topology no longer changes the start.

### Fixed
- The exact functions and eigenpair refinement compute in the default floating-point environment and restore the caller's environment on return, returning the same bits under non-default rounding modes or flush-to-zero.
- `output_lattice_split_k_partial`, `output_lattice_finalize_from_residues` and `output_lattice_integer_from_residues` return `Shape` for invalid lattice tiles, common-factor moduli or impossible lattice exponents.
- `beta_inc_certified` keeps the digits of a tail for tiny parameters below `3e-275`.
- `eig_cert` proves the Weyl radius with factor and solver errors, and `goal_cert` reports a noise floor above the matrix and widens for a skew part.

## [0.18.3] - 2026-12-29

### Fixed
- The C exponential rounds a subnormal result directly in units of the smallest binary64 value. The test covers both sides of a midpoint at each shift and the carry into the normal range.
- Rust and C use the same degree-seven polynomial and refine results near a rounding midpoint. MPFR agrees with the scalar and slice results at all 6,159 digest inputs for each of `exp_certified` and `expm1_certified`.
- `expm1_certified` keeps the subtracted unit near a rounding midpoint for arguments between 45 and 80. Near zero the scalar and vector kernels evaluate a compensated series directly.
- The C++ table helpers stay local to the library that includes the header, even when compiled without optimization.

## [0.18.2] - 2026-12-29

### Added
- The standalone C header `rgsafemath_exp.h` evaluates the same binary64 exponential as `rgsafemath_exp_certified` without linking the Rust library.

## [0.18.1] - 2026-12-29

### Fixed
- The C++ solver can prove exact zeros in columns with non-dyadic components by checking an integer multiple of the solution against the original matrix.
- The exponential table has internal linkage. Shared libraries that include the scalar header can link without exporting or resolving a hidden table symbol.

## [0.18.0] - 2026-12-28

### Added
- **Vectors of double-double numbers (`double_double`, `no_std`):** `dd_axpy`, `dd_divide` and `dd_dot` for slices of pairs `[f64; 2]`, in Rust only.
  An element of a sum or a quotient has the same bits at any place of the slice and on every CPU, from the accurate scalar algorithms of Joldes, Muller and Popescu (2017).
  The error of a dot product stays below `(n/16 + 12)^2 u^2` times the sum of the absolute products, `u = 2^-53`.

### Fixed
- On Linux, a shared library can hold `librgsafemath.a` and another static library written in Rust.
  The linker stopped at the hidden symbol `DW.ref.rust_eh_personality`.
- The `librgsafemath.a` of the Linux release packages links next to a static library that another Rust version built.
  Its symbols of the Rust standard library were global, and the linker stopped at `rust_eh_personality`.
- The release packages of the C library contain the `LICENSE` file.

## [0.17.0] - 2026-12-28

### Added
- The C++ solver certificate accepts a row executor. Both the solver and eigenpair checks reject missing, duplicate and out-of-range tasks before committing outputs.
- `scripts/build_jax_ffi.py` builds CPU handlers and optional CUDA kernels against the active JAX installation. Its standard output contains the shell exports for the libraries.

### Changed
- The positive definite solver retains exact residuals up to an 8 MiB workspace limit. The Cholesky bound updates trailing columns in panels.
- The optional LibTorch builder includes supported CUDA images for A100, H100 and SM 120 and records the compiler command and linked kernels.

### Fixed
- Both native builders link the archive reported by Cargo and preserve encoded Rust flags when requesting position-independent code.
- The CUDA XLA handler links its own runtime. The packaged operator checks require a non-executable stack.

## [0.16.1] - 2026-12-28

### Fixed
- The C++ scalar headers return the same bits with `-ffast-math` as without it.
  The exact sums lost NaNs and infinities, so a NaN from one rank could vanish from the total.
  With GCC at `-O3`, a total beyond the range of binary64 could come back from `assignReduction` as `DBL_MAX` instead of infinity.
  `exp_table` was wrong by about 0.2 percent, and with Clang `square_over` overflowed.
- `repro_dot` returns NaN for a NaN among its inputs in a `-ffast-math` build.
- `repro_dot`, `try_certified_dot`, `exp_table`, `log_table`, `log1p_table` and `square_over` return the same bits with `-funsafe-math-optimizations` alone.
  There the compiler dropped rounding errors, and the certified dot product accepted wrong values.
- `certify_spd_solution_cm`, `rounded_spd_solve_cm` and `rounded_symmetric_eigen_cm` return `inconclusive` in a `-ffast-math` build, where the compiler may reorder their error bounds.

## [0.16.0] - 2026-12-28

### Added
- The C++17 header `rgsafemath_exact.hpp` exposes `try_certified_dot` for callers that batch exact fallbacks. `repro_dot` uses this check before accumulating products exactly.

### Fixed
- The Meson build replaces Cargo libraries atomically and keeps identical outputs in place. Installed example links point to the files they describe.

## [0.15.0] - 2026-12-28

### Added
- The C++17 scalar headers provide `exp_table`, `log_table` and `log1p_table` with fixed evaluation order and no Rust runtime.
- Installed CMake targets and pkg-config files expose the scalar headers and the full library. Examples under `tests/installed` build against a relocated prefix.
- The C++20 headers `rgsafemath_solve.hpp` and `rgsafemath_eigensystem.hpp` certify binary64 rounding of positive definite solves and isolated symmetric eigenpairs from host or device solvers.
- `rgsafemath::square_over(x, weight)` keeps a finite weighted square when squaring first would overflow or underflow.
- The C++17 header `rgsafemath_exact.hpp` provides exact sums, dot products and triple products. Partial sums combine in one integer reduction, including infinities and NaNs. The number of factors per term sets the storage and message size.

### Changed
- Eigenpair refinement keeps the exact residual across corrections and applies the matrix only to the new vector.

### Fixed
- Statistical test inputs use identical arguments on systems with different math libraries.
- Eigenpair verification rejects overlapping arrays and incomplete, repeated or out-of-range column visits before writing any output.
- Meson and CMake keep the localized Rust archive unchanged on a rebuild with identical object code.

## [0.14.1] - 2026-12-26

### Added
- **Circular functions of an angle in radians (`circular`, `no_std`):** `sin_certified`, `cos_certified`, `sincos_certified` and `tan_certified` for every binary64 angle.
  The angle times `1/pi` is an unevaluated sum of 160 bits, and above `2^30` the 192 bits of `1/pi` that decide the result (Payne and Hanek).
- **Hyperbolic functions (`hyperbolic`, `no_std`):** `sinh_certified`, `cosh_certified`, `sinhcosh_certified`, `tanh_certified`, `asinh_certified`, `acosh_certified` and `atanh_certified`.
  Nothing cancels near a zero of the function.
- **Powers and roots (`power`, `no_std`):** `pow_certified` with the special cases of C99, `hypot_certified` and `cbrt_certified`.
- Slices of `sin`, `cos`, `sincos`, `sinh`, `cosh`, `sinhcosh` and `tanh`, which return the bits of the scalar functions.
- Rust, C, C++, Fortran and Python have all of them.
- **Rounding to one side (`outward`, `no_std`):** `add_up`, `sub_up`, `mul_up`, `div_up`, `sqrt_up` and the same five with `_down`.
  Each returns the number next to the exact result on its side, and an exact result unchanged.

### Changed
- The slices of `atan`, `asin` and `acos` take 3.0, 4.9 and 6.5 ns per number on a Ryzen 9 9950X, where they took 27, 30 and 29.
  They return the same bits.
  The functions that test their arguments are inline now.
  Compiled on their own, those helpers lack target CPU features, so each vector operation became a function call.

### Fixed
- Both `atan2_certified` and `angle_rad` retain the division residual and low quadrant-offset bits until final rounding. Output bits change as recorded in `tests/kernel_bits.rs`, and scalar and slice calls agree at subnormal midpoints.
- A long WebGPU `dot2` from Python on a slow machine returns its value.
  Python stopped its Node process after three minutes and reported that WebGPU is absent.
  It now waits longer as the input grows, as the runner does.

## [0.14.0] - 2026-12-26

The functions that `tests/kernel_bits.rs` covers return the same bits as in v0.13.0.
Results that were NaN, infinite or too narrow for no good reason are listed under Fixed.

### Added
- `erfcx_deriv_certified(x)` is the derivative of `erfcx` as a function of `x` alone.
  One rational function takes the place of `2 x erfcx(x) - 2/sqrt(pi)`, whose terms cancel.
  The largest error found is 0.503 ULP, where that of `erfcx_deriv` grows to 2e-14 of the result near `x = 10`.
  Rust, C, C++, Fortran, and Python have it, each with a slice.
  The Enzyme and JAX rules of `erfcx` call it.
  The JAX library has the new target `rgsafemath_xla_erfcx_deriv_certified_f64`, so build it again; until then, the gradient of `erfcx` in JAX is that of 0.13.0, with one warning.
- **Frames (`frameops`):** reductions, rotation and alignment of slices of coordinate rows.
  Every function does the same operations in the same order on every CPU and in every build, so its result has the same bits.
  - `frame_sum`, `frame_mean`, `frame_centroid`, `frame_covariance`, `frame_centered_covariance` and `frame_kinetic` keep what their additions and products round away.
  - `frame_exact_sum`, `frame_exact_mean`, `frame_exact_centroid`, `frame_exact_covariance`, `frame_exact_kinetic` and `frame_exact_sqdist` return the exact value, correctly rounded.
    They certify the rounding of a compensated sum, and need `ReproAcc` only where that fails.
  - `frame_rmsd`, `frame_rotate`, `frame_kabsch_rotation` and `frame_singular_values` compare and align two frames.
- **Batches of distances and wraps (`batchgeom`):** functions for open, orthorhombic and general periodic cells.
  - `open_dist2_many`, `open_pair_distances`, `dist2_ortho_many`, `dist2_ortho_pairs`, `dist2_wrap_many`, `dist2_wrap_pairs`, `wrap_ortho_many` and `wrap_many` store the bits of a plain loop over the rows.
    With AVX-512F and DQ they take eight rows at a time.

- A Morton, Hilbert, or Peano tile side above 1 stores one contiguous brick at
  that curve index.
  Inside the brick the last axis varies fastest, so face neighbors are fixed
  strides and SIMD lanes.
  A zero tile keeps the cell curve.
  Body `curve brick` selects that kernel and keeps the decode bits.
  The direct bodies on that storage use the same strides and do not gather.
- `StencilOptions::steps` on a row-major, blocked, or curve-brick grid keeps
  several steps in a cache tile.
  The tile copies contiguous runs.
  It does not gather a logical row one cell at a time.
  A grid of at most 8192 cells, and a working set that fits in L1, stays on one
  thread.
- `fused_norm_dot` reads two vectors once and returns both norms and their dot.
  The three results keep the bits of `blue_norm2` and `dot2`.
  `fused_norm_dot_parallel` merges chunks and can change those bits.
- `place_local` asks for the calling thread's memory node and reads each full
  page.
  It returns false when this host cannot place the pages.
  The values stay as they were.
- Batched `expm1`, `ln1p`, `atan`, `atan2`, `asin`, `acos`, `erf`, and `erfc`.
  Each lane follows the scalar operations, so the slice keeps the scalar bits.
  A parallel slice is a separate call and keeps those bits.
- Stencil bodies `shift`, `brick`, and `contig`.
  Shift builds the left and right faces from lanes already loaded.
  Brick keeps the ends of a step-1 line in those lanes.
  A blocked brick carries the neighboring tile faces in the same ordered sum.
  `contig` loads and stores contiguous centers of a prepared run.
  Ordered adds keep the bits of the decode body.
- `StencilOptions::steps` repeats one body.
  Zero and one run a single step.
  A count from 2 to 64 matches that many one-step calls.
  Row-major, blocked, and curve-brick layouts keep those steps in a cache tile.
  The C options field `reserved` carries that count.
- `rgsafemath_ln_slice` and `rgsafemath_ln_fast_slice`.
- `rgsafemath_norm2_plain` and `rgsafemath_dot_plain_simd`.
- `rgsafemath_angle_rad_plain`, `rgsafemath_angle_rad_with_norms`, and
  `rgsafemath_acute_angle_rad_with_norms`.
- Optional face-neighbor stencil bodies for grid storage orders.
  Row-major and blocked interiors use fixed strides.
  Morton, Hilbert, and Peano read a prepared neighbor table.
  Pairwise and fused bodies stay separate because they can change bits.
  A parallel chunk visits only its own lines.
- Optional memory walks for the plain norm and dot.
- Optional grid storage orders for scalars and 3-vectors.
- Optional masked-tail and unguarded length-3 plain norm and dot.

- **Optional IEEE binary128 (`binary128`)** is a software encoding.
  It has one sign bit and a 15-bit exponent.
  Its significand is 113 bits.
  Add, subtract, multiply, divide, square root, and fma are nearest-even.
  Conversions, text, reductions, and matrix products take the same options.
  AVX2, AVX-512, and NEON add finite normals of either sign in registers.
  SSE2 loads and stores each value and adds those normals with the scalar add.
  On x86_64, a finite normal product stays in an SSE2, AVX2, or AVX-512
  register.
  A subnormal product or a special input uses the scalar multiply for that lane.
  AVX-512 square root normalizes a short subnormal in registers.
  The other square-root tiers call that scalar root.
  The integer square root seeds the top 128 bits and repairs that seed.
  An odd tail stays on the scalar kernel, with no padded thread range.
  The plain dot and the matrix product use the same correctly rounded fma.
  On x86_64 with `std`, the column pack needs BMI2 and `k` of at most 1024.
  Every packed entry is at least 1 and below 2.
  Other builds and other inputs skip the pack.
  The C and C++ binary128 compiler type is available on Clang.
  The unit-binade short dot packs B by columns into panels of 16.
  Each output keeps one chain along k.
  An invalid operation returns the positive canonical quiet NaN.
  A NaN operand keeps its sign and payload.
  The compiler conversion uses the compiler's 113-bit binary128 type.
  GCC names that type `__float128` on x86 and `_Float128` elsewhere.
  Clang names `__float128` where that keyword exists.
  Clang on aarch64 Linux names `long double`.
  The float64 kernels stay the default.
- **WebAssembly (`wasm32-unknown-unknown` and `wasm32-unknown-emscripten`):**
  - `par` builds on both wasm targets.
    Rayon stays on native hosts.
    An Emscripten build with atomics runs those loops on `std::thread` when a
    second thread actually starts.
    Every other wasm build runs the same loops on the calling thread.
    The Pyodide wheel stays sequential because Pyodide will not load a pthread
    side module.
  - simd128 covers the lane kernels and `blue_norm2` when the target is built
    with `+simd128`.
    `simd_flags` bit 5 reports it.
    The product error of each lane still uses the correctly rounded software
    FMA.
  - `torch_ops`, `torch_autograd`, and `jax_ops` call the rgsafemath kernels on
    NumPy arrays in Pyodide.
    Pyodide 314 has no Torch or JAX wheel.
    `webgpu` refuses a GPU kernel when there is no device or no binary64 shader,
    and it does not return a host result.
  - The Pyodide CI job installs conda-forge LFortran 0.71.0 and runs
    `scripts/check_wasm_abi.sh`.
    That script runs the Fortran wasm test and requires
    `Fortran rgsafemath tests PASSED`.
  - `scripts/fresh_wasm.sh` runs the core library tests and the `kernel_bits`,
    `spd_factor`, `statistics_oracle`, `errors`, and `certified_hard_cases`
    suites on `wasm32-unknown-emscripten`.

### Changed
- `exact_gemm` with the automatic backend computes most outputs with about twice the working precision.
  A bound for the error certifies that such an output is the exact one, rounded once.
  The exact engines compute only the others, so every bit is the same as before.
  The other backends do not change.
- `repro_sum` and `repro_dot` certify the rounding of a compensated sum, and need an accumulator only where that fails.
  Their bits are the same as before.
- The factor behind `spd_solve_refine` and the refinement of eigenpairs takes eight rows and eight columns at a time, with the same bits.
- With the automatic backend, the dispatcher and the engine share one scan of the operands.
- The Python bindings build with PyO3 0.30 and the `numpy` crate 0.30.
  Rust 1.101 cannot compile the `numpy` crate 0.26 to 0.28 for 64-bit Windows.
- `crates/rgsafemath-python/Cargo.lock` is tracked, and wheels and source builds of the Python package use it.

- Binary128 square root normalizes a run of short subnormals in AVX-512
  registers before the same correctly rounded residual.
- A reproducible binary128 dot whose least bits fit the leading bins is summed
  exactly. A wider span uses the full bin array.
  Exponents that fit in one 384-bit window add the exact products with AVX-512
  IFMA, and those bits match the scalar window.
  A wide nonnegative dot whose largest product is at least `2^16384` is positive
  infinity, or the largest finite value toward zero.
  `share` selects how many elements a worker needs before a split.
  Zero keeps the built-in floor, so a short slice stays on the caller.
- On AVX-512, `blue_norm2` keeps Knuth's two-sum for the first 2048 aligned
  entries.
  The tail uses one product step when every tail entry is finite and at least
  `2^-420`.
  That step also requires every lane sum to dominate twice the largest tail
  square.
  The product step matches the two-sum pair, so the certified bits stay.
  Once a chunk of that tail has failed the proof, the product step stops.
  That tail then uses Knuth's two-sum once.
  On AVX2, a square that fits the lane sum uses a fast two-sum.
  A larger square uses Knuth's two-sum.
  `dot2` unrolls Knuth's two-sum across 32 entries on AVX-512.
- Rows narrower than 8 share one SIMD register when at least eight rows are
  present.
  `dot2_rows` and `blue_norm2_rows` keep the bits of one certified call per row.
- `fused_norm_dot_parallel` runs the vector kernel on each chunk.
  One thread, and a pair shorter than 4096 values, stays on `fused_norm_dot` and
  keeps its bits.
  The parallel merge can still differ from one serial pass.
- A parallel stencil launches only at 65536 stored scalars or more.
  A threshold of zero is still no floor.
- Several steps on a row-major grid of at least 4096 by 4096 run inside one
  cache tile.
  A blocked grid repeats the one-step body, so that call does not gather each
  logical row.
- Batched `atan`, `asin`, `acos`, `erf`, and `erfc` follow the scalar
  double-double steps on the arguments those functions accept.
  The 33rd arctangent entry is its own vector class, and so is the `asin` or
  `acos` ratio that lands on that entry.
  A nonzero subnormal `erf` argument still uses the scalar function.
  `erfc` outside `[-26, 26]` does too.
  Every covered lane keeps the scalar bits.
- Batched `atan2` sends a uniform sign of finite nonzero `x` through the
  arctangent slice and adds or subtracts `pi` when `x` is negative.
  A mixed sign, a zero, or a non-finite value still uses `atan2_certified`.
- The row-major face-neighbor interior uses dense AVX-512 lanes, including a
  short tail.
- A parallel row-major chunk visits only the rows in its range.
- `StencilTable::Reuse` keeps a prepared table in a four-slot reuse cache.
  The cache keeps a grid of at most one million cells.
  `StencilTable::Rebuild` builds a table on every call that needs one.
  `StencilTable::Rebuild` stays the default.
  The default row-major strided SIMD body reads its neighbors directly.
- The optional length-3 header dot checks the top byte of each entry.
  A maximum in `[0x27, 0x57]` returns the same plain sum as the C ABI.
  Other inputs keep the existing short path.

### Fixed
- On WebAssembly, an invalid software fused multiply-add returns the NaN that
  the host runtime produces, instead of a sign chosen when the crate was built.
- The long-dot grep test finds the `grep` that ships with Git for Windows before
  it skips.
- The WebGPU `dot2` lanes dispatch waits longer as its input grows.
  A software adapter needs more than two minutes for the 1456000-pair dot.
- The Highway kernels declare their native-FMA helpers only on a native-FMA
  target.
  A baseline target no longer rejects those declarations as unused.
- The documentation build repairs Doxygen index anchors and FORD type links.
  Doxygen 1.18 writes `index__7E` for the destructor letter and leaves some
  index letters without an anchor.
  FORD can write the absolute build path into a return-value type link.
- The crates.io publish workflow gives `id-token: write` to the publish job alone.
  The workflow itself keeps read access.
- On Linux the Meson and CMake builds keep only the `rgsafemath_` functions
  global in the static archive.
  Darwin and Windows leave that archive unchanged.
  The Rust standard-library symbols in the Linux archive no longer collide
  with another Rust archive.
- The Fortran test stores each compensated result before it checks an infinity
  or a large sum.
  The Meson Fortran build accepts that test with warnings as errors.
- The `simd128` sums, dots and matrix-vector products return the finite result when a running sum overflows.
  They returned NaN for terms whose exact sum is finite.
- `Interval::widen` encloses the exact result of one operation also when that result underflowed or overflowed.
  `widen(1e-200 * 1e-200)` was `[0, 0]` and is `[0, 5e-324]`.
  `widen(f64::MAX + f64::MAX)` was `[inf, inf]` and is `[f64::MAX, inf]`.
  A zero that is exact gets the wider interval too, so use `Interval::point` for an exact value.
- The bounds of `goal_cert_gp_posterior` and `goal_cert_pcg_refine` cover a residual that underflowed to zero.
  They took it for an exact zero, and could return an interval of zero width beside the true mean.
- The bound of `comp_clenshaw` covers underflow.
  It was zero for subnormal coefficients whose value was rounded.
- A reduction with axis `()` returns the array at every rank, including a 0-d value.
  A payload NaN stays as it is.
- The WebAssembly build compiles again.
  The norm window caps the length at `2^40` in 64 bits.
- The C++ header test runs on a CPU without AVX or FMA.
  That test and the later C and C++ linkage units use `-march=x86-64`.
  That job runs on ubuntu-24.04, whose compiler and C library are baseline.
- The C++ header caps the norm window at `2^40` in 64 bits.
  A 32-bit SSE2 unit can include the header again.
- A wide reproducible binary128 dot uses the full bin array when it drops a
  product. A dropped tail can have the other sign, cancel, or carry through
  the kept bits into the round bit.
- `exact_gemm`, `gemm_dot2`, `ozaki2_gemm` and `blue_norm2_rows` return in a forked child process, such as a worker of `multiprocessing` on Linux.
  A child has no threads in its pool, and 0.13.0 waited for them forever.
- A parallel loop ends when its rows are done, also while threads of the pool are still asleep.

- The binary128 square root of a short subnormal keeps every significand bit.
- The blocked stencil zeros only the padding cells of a padded tile.
- Prepared SIMD stencil runs write every component of an array-of-structures
  cell.
- A fused stencil center uses `fma_f64`, so that body builds without `std`.
- `sqrt`, `abs`, `*` and `/` of a C++ `Interval` with a NaN end return NaN.
  They dropped the NaN and returned an interval of numbers.
- `Interval::midpoint` and the C++ `Interval::mid` stay finite for large ends.
  The C++ comparisons use `mid`, so they order large intervals again.
- `ErrorClass::rel_bound` uses the full 64-bit count on a 32-bit target.
  It dropped the high half, and a count of `2^32` had a bound of zero.
- The backward error of `spd_solve_refine` and `max_rel_residual` of the
  generalized eigenproblem are zero only for an exact zero residual.
  They were also zero for a residual that underflowed.
- The variances of `WelfordState` and the `m2` of `chan_merge` keep a NaN.
  They turned it into zero.
- The C++ `sqrt` of an `Interval` below zero is NaN.
  It was a tiny interval around zero.
- The C++ `sqrt(dd64)` of infinity is infinity. It was NaN.
- `mgs2_reorthogonalize` returns NaN for a column with a NaN or an infinity and for every column after it.
  It returned zero for that column without a warning.
  It also keeps the direction of a finite column whose norm overflows or is subnormal.
- `ruiz_equilibrate` returns NaN for a matrix with a NaN or an infinity.
  It ignored a NaN and returned scales for the other entries.
- `+`, `-`, `*` and `/` of the C++ `dd64` return infinity for an infinite operand and for an overflow, and zero for a finite value over infinity.
  They returned NaN. Finite results keep their bits.
- `sum2`, `dot2` and the other compensated sums and products return the infinity of plain arithmetic for an infinite term and for a sum that overflows.
  They returned NaN, because an infinity has no error to compensate.
  The same holds for `Sum2`, `Neumaier`, `sum_k`, `dot_k`, `fab_sum`, `comp_horner`, `comp_clenshaw`, `gemv_dot2`, `gemm_dot2`, `dot2_rows`, `csr_dot2_residual`, the compensated binary128 reductions, and the Highway and CUDA kernels.
  `frame_sum`, `frame_centroid` and the frame covariances follow the same rule.
  Finite results keep their bits.
  WebAssembly and WebGPU users get the new values too, also from `rgsafemath.webgpu.sum2` and `rgsafemath.webgpu.dot2`.
  `sum2([1e308, 1e308])` was NaN with the bits `0xfff8000000000000` there and is infinity, `0x7ff0000000000000`.
- The same functions return the finite sum where only a term, a product, a running sum or an error of it overflows.
  `sum2` of `[-3.5594711432566133e307, 1.7976931348623157e308]` was NaN, and `[MAX, MAX, -MAX]` was infinite.
  They now take the exact sum in that case and round it once.
  A true overflow is still infinite.
  This also covers `one_minus_sum`, `simpson_sum_certified`, `fused_norm_dot`, `ozaki2_dot`, `ozaki2_gemm`, the exact frame functions, and `norm2` of binary128 numbers.
  `rgsafemath.webgpu.sum2` and `rgsafemath.webgpu.dot2` take that exact sum on the device.
  `webgpu.dot2` stays infinite or NaN where a product needs the wide accumulator, which the shader does not have.
  Where `sum2`, `dot2`, `dot2_rows` or `gemv_dot2` returns NaN, it has the bits of the first NaN in the order of the terms, also in WebAssembly.
  A streaming `Sum2` does not keep its terms.
  It now takes `MAX` as a term, but stays infinite once its running sum has overflowed.
- `frame_mean` and `frame_exact_mean` of finite numbers are finite, also where the sum is not.
- `+` and `-` of the C++ `dd64` return the finite sum for a second operand of `MAX` or `-MAX`.
  Some of these sums were infinite.


## [0.13.0] - 2026-12-24

### Fixed
- The exported Rust tutorial names `rgsafemath-core` 0.13.
  A version bump updates that exported copy without emacs.
- The Meson and CMake builds find the library under `CARGO_BUILD_TARGET`.
  They use that directory when the variable is set.
  CMake keeps the target in the cache variable `RGSAFEMATH_CARGO_TARGET`.
  CMake requires 3.22.
  On a Windows host, CMake treats a backslash in a target path as a separator.
  CMake copies that library to `rgsafemath-stage/`.
  A backslash in the target path stays in the Cargo output directory on Linux.

### Added
- Every error type implements `core::error::Error`, with and without the feature `std`, so `?` works in a function that returns a boxed error. `SimpsonError` and `CenteredCrtError` say in words what was refused.

## [0.12.0] - 2026-12-24

Every function of v0.11.0 returns the same bits as before.
The one exception is the sign of a NaN, named under Fixed.

### Added
- **Cholesky factor of a symmetric positive definite matrix (`spd`):**
  - `SpdFactor` factors `A + shift I` from the lower triangle of `A`, in row-major or column-major order. A pivot that is not finite and positive is `SpdFactorError::Pivot` with its column and its value. No entry is ever replaced by a floor. `factor_with_shifts` takes the first shift of a list for which the factorization completes, and `shift` tells which one that was.
  - Every inner product is compensated. With `u = 2^-53` and `M = A + shift I`, the product `L L^T` differs from `M` by at most `4 u sqrt(m_ii m_jj)` in entry `(i, j)`. A solution leaves a residual of at most `8 u |L| |L^T| |x|`. Both hold for every order up to `2^25`. Scaling rows and columns by powers of two changes no digit of the factor, so no equilibration is needed.
  - On one core of a Xeon Platinum 8358 a factorization takes 3.4 times as long as a loop with ordinary products at order 10, 1.3 times at 50, and 0.58 times at 200.
  - `solve`, `forward`, and `backward` take one or several right-hand sides. The factor also gives the log-determinant, the inverse, and an estimate of the condition number in the 1-norm.
  - `proves_positive_definite` proves that all eigenvalues of `A + shift I` are positive, by the theorem of Rump (BIT 46, 433, 2006).
  - C has `rgsafemath_spd_factor_new`, `_free`, `_dim`, `_shift`, `_log_det`, `_cond_one`, `_lower`, `_inverse`, `_forward`, `_backward`, and `_solve`, and `rgsafemath_proves_positive_definite`. C++ has the class `rgsafemath::SpdFactor` and `rgsafemath::proves_positive_definite`.
- **Functions behind error bars and tests (`statistics`):**
  - `ln_gamma_certified` for every real argument, with a largest error of `0.506 ULP` that holds next to the zeros at 1 and 2. Below -2 an absolute error of `2^-63` comes on top.
  - `ln_beta_certified`, with a largest error of `0.501 ULP`. An absolute error of `2^-70` comes on top, which counts next to the curve through `(1, 1)` where the logarithm is zero.
  - `beta_inc_certified` takes `x` and `1 - x` and returns both tails of the regularized incomplete beta function, each within `0.501 ULP`.
  - The Student t distribution for every real `nu > 0`: `student_t_cdf_certified` and `student_t_sf_certified` (`0.501 ULP`), and the inverse `student_t_quantile_certified` (`0.502 ULP`).
  - The standard normal distribution: `normal_cdf_certified` and `normal_sf_certified` (`0.511 ULP`, down to subnormal tails), `normal_pdf_certified` (`0.502 ULP`), and the inverses `normal_quantile_certified` and `normal_isf_certified` (`0.508 ULP`).
  - C has them with the prefix `rgsafemath_`, and C++ in the namespace `rgsafemath`.
  - The page on the kernels compares their speed and accuracy with `libm`, glibc, and `statrs`.
- **Composite Simpson rule (`simpson`):**
  - `simpson_weights_certified` returns the weights of equally spaced nodes, each within `0.501 ULP`. `simpson_sum_certified` adds up samples in twice the working precision and rounds once.
  - An even number of intervals uses the weights `h/3, 4h/3, 2h/3, ..., h/3`. An odd number, at least three, uses that rule on the first `n - 3` intervals and `3h/8` times `1, 3, 3, 1` on the last three. Fewer than two intervals, and a value that is not finite, are `SimpsonError`.
- **Reference values for `statistics` (`scripts/certify/statistics_oracles.py`):**
  - It computes them with 256-bit `mpmath`, and `--check` compares the stored table. `tests/statistics_oracle.rs` holds the functions to their stated errors at these values and checks identities.
- **Search for the largest errors of `statistics` (`scripts/certify`):**
  - `sweep_hard_cases.c` covers the functions of one argument with 35 more intervals. `sweep_statistics.c` draws 10^7 to 10^8 samples from each of 45 boxes for the functions of two and three arguments.
- **WebAssembly (`wasm32-unknown-unknown` and `wasm32-unknown-emscripten`):**
  - `scripts/build_pyodide_wheel.sh` builds the core for `wasm32-unknown-unknown` and a PEP 783 wheel for Pyodide 314 (`cp314-cp314-pyemscripten_2026_0_wasm32`). The driver is CPython 3.14.
  - `Instant::now` is not called on `wasm32-unknown-unknown`. The `par` feature is refused on the whole wasm family.
  - `register_cuda_ops` and a CUDA `register_xla_ffi` raise `RuntimeError` there. A stable library that reports CUDA is refused the same way.

### Changed
- **Compensated matrix-vector product (`eft`):**
  - With AVX-512, `gemv_dot2_colmajor` takes the last rows of a column in one masked step instead of up to seven scalar ones.

### Fixed
- **Square root of builds without `std` (`siam`):**
  - For a negative number it returns the NaN of the processor, as the instruction does. Its sign bit was set on every processor, which is right on x86 only.

## [0.11.0] - 2026-12-23

Most elementary and special functions return other bits than in v0.10.1, because their largest errors are smaller.
`exp`, `erfcx`, `atan`, `half_minus_atan_over_pi`, the first output of `sinhc_pair`, the reductions, and the exact products keep their bits.
A function still returns the same bits on every architecture.
The speeds below compare medians of both versions on a Ryzen 9 9950X, a Xeon Gold 6248R, and an EPYC 7713.
`benchmarks/results/v0.10.1_to_v0.11.0` has all of them.

### Added
- **Derivative of `erfcx` (`special`):**
  - `erfcx_deriv` and `erfcx_deriv_slice` take `x` and `erfcx(x)`. C has `rgsafemath_erfcx_deriv_slice`; C++, Python, and Fortran have `erfcx_deriv_slice`. The Enzyme, JAX, and PyTorch rules call it.
  - From `x = 10` on it is an asymptotic series that does not cancel, with a largest error of `0.510 ULP`. Below, the relative error grows to about `2e-14`.
- **Exact products into a given slice (`centered_crt`):**
  - `exact_gemm_dispatch_into` and `exact_gemm_dispatch_colmajor_into`. The C ABI calls them and no longer copies the result.
- **Search for the largest errors (`scripts/certify/sweep_hard_cases.c`):**
  - It draws 10^8 inputs from each of 134 intervals. `hard_cases.json` keeps the worst 218 inputs of 22 functions. `verify_ulp.py`, `audit_v020_binary_ulp.py`, and `tests/certified_hard_cases.rs` evaluate them again and fail above the documented maxima.
- **Reference for the exact products (`scripts/certify/exact_product_oracle.py`):**
  - It compares every engine, the residuals, and the slices of the compiled library with integer arithmetic of its own, on random operands of many kinds. All arrays end or start at a page without access. CI runs it for 90 seconds.
- **Derivation of the kernel constants (`scripts/certify/kernel_tables_derive.py`):**
  - It computes the logarithm table and the polynomials of `erf`, `phi1`, `phi2`, `sinpi`, `cospi`, and `sinhc_pair`. `--write` puts them into the sources, and `--check` compares them.
- **Bit-exactness tests (`tests/kernel_bits.rs`):**
  - One digest for each of 65 functions, with and without `std`. CI compares them on aarch64 Linux and macOS, on x86-64 Windows, and on emulated x86-64 CPUs without FMA and with AVX2. The tests of the exact products run there too.
- **Comparison of two builds (`benchmarks/bench_compare.c`):**
  - It loads two C libraries, times them in interleaved rounds, and counts the outputs that differ. It covers the functions, their slices, and 451 exact products.
- **Calibration of the dispatcher (`examples/exact_gemm_arms.rs`, `scripts/fit_dispatch_prior.py`):**
  - The example times the four engines on 252 products. The script fits the starting coefficients of the dispatcher to these times, and `--check` compares them with `dispatch.rs`.

### Changed
- **Logarithms (`elem`, `siam`, `special`):**
  - `ln`, `ln1p`, `log1mexp`, `log_sinh_positive`, `log_add_exp`, and Lambert W share a table-driven logarithm in double-double.
  - Largest errors found, in ULP: `ln` 1.41 to 0.501, `ln1p` 1.78 to 0.501, `log1mexp` 2.53 to 0.502, `log_add_exp` 2.21 to 0.501, `lambert_w0` 1.21 to 0.519, `lambert_wm1` 1.00 to 0.509. `log_sinh_positive` goes from 1.94 to 0.501 below `x = 0.5`.
  - The constants `LN_DEGREE`, `LN_PANEL_WIDTH`, `LN_PANELS`, and `LN_POLY_ABS_BOUND` are gone.
- **Error functions, exponential integrators, and trigonometric functions (`elem`, `special`):**
  - The leading terms carry their rounding errors.
  - Largest errors found, in ULP: `erf` 0.872 to 0.505, `erfc` 0.676 to 0.511, `expm1` 0.587 to 0.502, `phi1` 0.585 to 0.519, `phi2` 0.538 to 0.508, `sinpi` 0.702 to 0.511, `cospi` 0.700 to 0.511, and the second output of `sinhc_pair` 0.562 to 0.510.
- **Speed of the functions (`eft`, `lanes`):**
  - The scalar functions use the FMA instruction whenever the CPU has one, also in a build for baseline x86-64. They are 1.08 to 7.4 times as fast.
  - The slices of `exp`, `erfcx`, `phi1`, `phi2`, `sinpi`, `cospi`, and `sincospi` share one body with the scalar functions and take four vectors at a time. They are 1.07 to 3.0 times as fast.
- **Exact products (`exact`):**
  - `gemm_exact_residual` and `exact_gemm` scan both operands once and give all products of an output a common unit. Up to 126 bits, an entry becomes a 64-bit integer and an output is one 128-bit sum. Wider products add up on a fixed grid of words, and the carries run once per output.
  - Geometric means over 451 products, on one core of the three CPUs: `bounded_limbs` is 5.27, 4.57, and 4.76 times as fast, `sparse_panel` 2.92, 2.90, and 2.91 times, and `gemm_exact_residual` 3.20, 3.00, and 3.13 times. The few products that got slower take 2 to 11 us and reach at least 0.78 times the former speed.
  - A short loop stays on the calling thread. A longer one starts there at once, and threads of the pool join it. v0.10.1 woke the pool for every product with more than one row.
  - `ExactResidualEngine::Auto` compares the expected times of the two engines. `DeferredDense` leaves a product to the packed engine if that is expected to save 30 percent of the time.
- **Automatic choice of `exact_gemm` (`centered_crt`, `dispatch`):**
  - The dispatcher starts from a calibration. Its first choice takes 1.007 times as long as the fastest engine on average and 1.36 times at worst, against 1.71 and 382 times with the former coefficients.
  - `context_features` returns the expected times of both engines in place of the numbers of products. No plan recommends a CRT engine any more.
  - The plan of a product needs one scan of its operands, which also finds infinities and NaNs.
- **SPD refinement (`eig_cert`):**
  - `spd_solve_refine_colmajor` forms the residuals of all right-hand sides in one exact product and uses each of them twice. It is 0.95 to 1.33 times as fast, because the exact factorization takes most of the time.
- **Weekly statistics:** the workflow commits them to `develop` and no longer keeps a branch.

### Fixed
- **Slow start of `exact_gemm` with the automatic choice (`centered_crt`, `dispatch`, `hwtopo`):**
  - The dispatcher could pick one CRT engine, run the other, and credit the time to the one that ran. The picked engine kept its low starting cost and was picked again.
  - The first product of a process loaded `libhwloc` and counted the whole machine, only for the size of the L2 cache. That took about 3.5 ms on the Ryzen 9 9950X and 80 to 300 ms on the EPYC 7713. A short probe now reads sysfs.
  - The first products of a process are 21.2, 27.7, and 19.3 times as fast on the three CPUs (geometric means over 136 products), and none is slower. On the Ryzen 9 9950X a dense `32x32x32` product takes 18.5 us instead of 733 us.
- **Fused multiply-add in builds for baseline x86-64 (`eft`):**
  - These builds called `fma` of the C library. On Windows it does not always round correctly, and the one of musl returns `+0` for a negative product that underflows. Outside glibc they now use the instruction after a check of the CPU, or an exact software FMA.
- **`erfcx` on CUDA for negative arguments (`rgsafemath_cuda_ops.cu`):**
  - It used `exp` of the CUDA library, so 395,211 of 2,000,000 results in `(-26.7, 0)` differed from the CPU on an RTX 5070. Now none differ.
- **Derivative of `erfcx` in the Enzyme, JAX, CUDA, and PyTorch rules:**
  - The Enzyme, JAX, and CUDA rules subtracted two nearly equal terms up to `x = 1e4`, with a relative error of up to about `2e-8`. They now use the series from `x = 10` on. The Enzyme and JAX rules return `-inf` instead of NaN where `erfcx` overflows.
  - The CPU and CUDA rules return the same bits. The macros `RGSAFEMATH_TWO_OVER_SQRT_PI_HI`, `RGSAFEMATH_TWO_OVER_SQRT_PI_LO`, and `RGSAFEMATH_INV_SQRT_PI` of `rgsafemath_enzyme.h` are gone.
- **Enzyme rules of `phi1`, `log_sum_exp`, and `dot2`:**
  - They wrote `a * b + c`, which a compiler may fuse or not, so the bits depended on the target. They now call `fma`.
- **`rgsafemath_enzyme.h` in C with `-Wpedantic -Werror`:** the registration tables compile.
- **Highway backend on AArch64 (`integrations/highway`):**
  - The double-double helpers kept vectors in a struct, which SVE types do not allow, so GCC rejected the file. It now compiles with Highway 1.0.7 and 1.4.0. The test runs every vector target of the CPU.
- **Accuracy figures:**
  - The header and the documentation gave bounds that `ln`, `ln1p`, `log1mexp`, `erf`, `erfc`, and other functions exceeded. The reference page on the kernels now lists the largest error found for each function and describes the search.
  - `verify_ulp.py` modelled the logarithms of v0.1.0. It now follows `elem.rs`, and `--lib` measures the compiled library.
  - `aaa_sollya_derive.py` always ended with an error. It now writes the comparison in `aaa_erfcx_report.json`.
- **Documentation:** seven pages under `docs/source` had drifted from their Org sources.

## [0.10.1] - 2026-12-20

### Fixed
- **AArch64 NEON compilation (`eft.rs`, `siam.rs`):**
  - Copy sibling NEON vector lanes before mutable borrows in `sum2_neon`, `dot2_neon`, `blue_norm2_pass_neon`, and `chord_pass_safe_neon`, and mark the NEON helpers with `#[target_feature(enable = "neon")]` so `aarch64-unknown-linux-gnu` and `aarch64-apple-darwin` build cleanly without errors or warnings under Rust 2024.

## [0.10.0] - 2026-12-20

### Added
- **Zero-copy column-major (`_cm`) C11, C++20, Eigen3, and Fortran 2008 matrix kernels:**
  - Added Rust (`*_colmajor`), C11 (`rgsafemath_*_cm`), C++20 (`include/rgsafemath.hpp`), Eigen3 (`include/rgsafemath_eigen.hpp`), and Fortran 2008 (`fortran/src/rgsafemath.f90`) zero-copy column-major entry points for `ruiz_equilibrate`, `gemv_dot2`, `gemm_dot2`, `ozaki2_gemm`, `gemm_exact_residual`, `exact_gemm`, `goal_cert_gp_posterior`, and `goal_cert_pcg_refine`, plus `rgsafemath_blue_norm2_rows` in C11 and C++20.
  - Column-major matrix products (`gemm_dot2_colmajor`, `ozaki2_gemm_colmajor`, `gemm_exact_residual_colmajor`, `exact_gemm_colmajor`) exploit the transpose identity `(A B)^T = B^T A^T`, avoiding row-major staging allocations and transposes for Eigen, LAPACK, and Fortran callers.
  - `rgsafemath_eigen.hpp` routes column-major Eigen matrices directly to the `_cm` kernels without allocating temporary `RowMajor` copies.
- **Header-only double-double (`dd64`) arithmetic in `include/rgsafemath_eigen.hpp`:**
  - Added `rgsafemath::dd64` with `two_sum`, `quick_two_sum`, `two_prod`, `+`, `-`, `*`, `/`, and `sqrt`, guarded by `detail::round_barrier` (`include/rgsafemath.hpp`) and function-scoped `#pragma clang fp contract(off)` so inline EFT code remains safe under `-O3 -ffp-contract=fast` without breaking GCC inlining.
- **PyTorch paths after TorchScript (`rgsafemath.torch_ops`):**
  - All ten custom ops register vmap, fake, and a single-level autograd kernel, so `torch.func` `grad`, `jacrev`, `jvp`, and `jacfwd` run on the raw ops.
    `jvp(grad(op))` raises instead of returning a silent zero tangent.
    Nested `jvp` and nested reverse transforms such as `jacrev(jacrev(op))` raise too, and `create_graph` double backward is the second-order path.
    `torch.func` reverse mode on a tensor that plain autograd records raises too, because an outer `backward` would hold the op output fixed.
    `jvp` of a complex sum or dot keeps the imaginary part.
  - `sum2`, `repro_sum`, `dot2`, `repro_dot`, `log_sum_exp`, `ozaki2_matmul`, and `gemm_exact_residual` return float64 for float16, bfloat16, and float32.
    `erfcx`, `erfcx_deriv`, and `lambert_w0` compute in float64 and round once to the input dtype.
    Complex sums and dots are bilinear and pull back with `grad * conj(other)`.
    A complex dot puts every bilinear product in one real reduction, so `[1e16+1e16i, 1]` dot `[1+i, 1]` has real part 1.
    CUDA kernels for the sums, dots, `erfcx`, and `erfcx_deriv` require float64.
    `lambert_w0`, `log_sum_exp`, and both matrix products reject every CUDA tensor before that dtype check.
    Integers, bools, float8, and mixed dtypes raise `TypeError`.
  - Sparse sums add stored coefficients, including uncoalesced COO duplicates.
    The certified sum of the uncoalesced `[1e16, 1, -1e16, 2]` at one index is 3.
    `coalesce` first rounds those duplicates with PyTorch's sum and gives 2.
    Reductions on a sharded DTensor gather first and return the full certified value on every rank.
    A `Partial("sum")` input is reduced by PyTorch before that kernel, so the result is not the certified sum of the stored partials.
    Nested tensors raise `TypeError`.
    `repro_sum` of dense `-0` is `-0`.
    A negated `ZeroTensor` is resolved to dense `+0` before that kernel, so its `repro_sum` is `+0`.
  - `export`, `run_decompositions`, and `aoti_load_package` bit-match eager for every op.
    `scripts/build_stable_torch.py` is an optional LibTorch stable-ABI library selected with `RGSAFEMATH_STABLE_LIB`.
    `pip install` skips it.
  - `repro_sum` and `repro_dot` keep one bit pattern across order, thread count, `torch.compile`, export, deterministic algorithms, and `TORCHINDUCTOR_BATCH_INVARIANT`.
    Ozaki Scheme II on `[1e16, 1, -1e16]` times ones returns 0 inside the bound `0x402800000000000b`.
  - How-to: `docs/orgmode/howto/pytorch_after_torchscript.org`.
    Dtype rules: `docs/orgmode/explanation/dtype_policy.org`.

### Changed
- **Cross-architecture 0-bit exact SIMD reductions and special-function kernels (`eft`, `siam`, `elem`, `special`, `dispatch`, `goal_cert`, `integrations/highway`):**
  - Standardized length-indexed lane topologies (`1 / 8 / 16` lanes in `sum2` and `dot2`; `1 / 4 / 8` lanes in `blue_norm2` and Kahan chord-angle passes) with identical `c0 + (e + c1)` pairwise lane merges across AVX-512F, AVX2+FMA, AArch64 NEON, scalar FMA, and `no_std` scalar paths.
  - Aligned scalar, SIMD, and Google Highway transcendental/special kernels (`exp`, `erfcx`, `phi1`, `phi2`, `sinpi`, `cospi`, `sincospi`, `log_sum_exp`, `ln_certified`) to exact IEEE-754 FMA (`fma_f64`) and replaced approximate `no_std` `sqrt` / `ln` / `sin` / `cos` helpers with exact IEEE-754 `sqrt_f64`, `ln_certified`, and `sincospi_certified` so `no_std`, `std` baseline, and `-C target-cpu=native` produce identical bits (`0` bits diff across `413` Rust checks and `370` C ABI checks).
  - Fixed Google Highway FMA gating (`HWY_NATIVE_FMA` / `MulAdd` parity) and namespace-scoped `HWY_DYNAMIC_DISPATCH` in `integrations/highway/rgsafemath_highway.cc` so static single-target (`-DHWY_COMPILE_ONLY_SCALAR`) and dynamic multi-target (`AVX3_ZEN4`, `AVX2`) builds all achieve `0 ULP` across all 7 kernels (`erfcx`, `exp`, `phi1`, `phi2`, `sum2`, `dot2`, `log_sum_exp`).
- **SIMD-accelerated compensated norms, angles, sums, and orthogonalization (`siam`, `eft`):**
  - Replaced scalar Blue-norm and Kahan chord-angle loops with fused AVX-512F / AVX2+FMA / AArch64 NEON compensated reductions in `blue_norm2`, `blue_norm2_rows`, `angle_rad`, `acute_angle_rad`, `sum2`, and `dot2` with zero heap allocations for Kahan angles.
  - Accelerated `comp_clenshaw`, `mgs2_reorthogonalize`, `subspace_angles_rad`, and `ruiz_equilibrate_colmajor` with fused compensated inner products and column-contiguous memory access.
  - Paired ABBA median-latency benchmarks (5 interleaved ABBA rounds, 10 runs each, `-O3 -ffp-contract=fast`, Ryzen 9 9950X, with cross-ISA 0-bit exactness enabled) against `v0.9.0`: `dot2` `2.24x` (`n = 4`), `3.21x` (`n = 8`), `1.12x` (`n = 64`), `1.00x` (`n = 1024`); `sum2` `1.00x` (`n = 4`), `1.04x` (`n = 64`, `n = 1024`); `blue_norm2` `2.52x-39.18x` (`n = 4..65536`, `422.8 us -> 10.8 us` at `n = 65536`); `angle_rad` `1.74x-31.69x`; `acute_angle_rad` `1.77x-32.18x`; `comp_clenshaw_64` `1.63x`; `mgs2_128x16` `1.91x`; `subspace_angles_128x8` `11.60x`; `eigen_gemv_dot2_256` `6.75x`; `eigen_gemm_dot2_64` `1.19x`; `eigen_ruiz_256` `1.39x`; `eigen_goal_cert_gp_96x6` `1.09x`; `eigen_goal_cert_pcg_96x6` `1.12x`; and `dd64_dot64` `1.37x`.

### Fixed
- **Subnormal underflow in Kahan `angle_rad` and `acute_angle_rad`:**
  - Rescaled subnormal inputs (`||u||, ||v|| < 2^-511`) by an exact power of two (`ldexp`) before computing Kahan's `2 atan2(||u'|| v' - ||v'|| u'||, ||u'|| v' + ||v'|| u'||)` half-angle formula, eliminating subnormal product underflow. On `1e-160` scale inputs, `angle_rad` and `acute_angle_rad` improve from `9.99994433575848978e-161` (`5.57e-6` relative error) to bit-exact `9.99999999999999989e-161` (0 ULP).
- **Fortran 2008 module exports (`fortran/src/rgsafemath_ffi.f90`):**
  - Exported the newly added `_cm` and `blue_norm2_rows` C binding symbols in `rgsafemath_ffi` and cleaned real equality comparisons in `fortran/test/test_rgsafemath.f90` under `-Wall -Wextra -Werror`.

## [0.9.0] - 2026-12-19

### Added
- Use `rgsafemath.blue_norm2_rows` to compute a length for every row of a NumPy array. It preserves the leading dimensions, accepts strided input and applies the same compensated reduction as `blue_norm2` to each row. The [force example](https://rgsafemath.rgoswami.me/tutorials/getting_started_python.html) covers a trajectory with widely separated scales.

## [0.8.1] - 2026-12-19

### Fixed
- **Kato-Temple radius of the full-spectrum eigenvalue certificate (`eig_cert`):**
  - The tightened radius was evaluated about the rounded eigenvalue as if it were the exact Rayleigh quotient, so it could fall below the rounding error of that quotient. For `A = diag(1, 2)`, `B = diag(3, 1)` and `x = e1` the returned eigenvalue is the correctly rounded `1/3`, the reported radius was `2.05e-34`, and the true error is `1.85e-17`.
  - The certificate now bounds the distance `d` between the returned center and the exact Rayleigh quotient from outward-rounded enclosures of `x^T A x` and `x^T B x`, and reports `min(Weyl, d + rho^2 / (g - d))`. An overlapping disk, an incomplete spectrum or an uncertain separation returns the Weyl radius as before.

### Changed
- **Disk checks in the full-spectrum certificate:** centers are sorted once, disjointness is an adjacent-pair test and the nearest exterior disk is one of two neighbours, so the checking work falls from `O(n^3)` to `O(n log n)`.

## [0.8.0] - 2026-12-19

### Added
- **Certified symmetric GEV and equilibrated SPD refinement (`eig_cert`, `no_std + alloc`):**
  - `sym_gev_exact_residual` and `sym_gev_exact_residual_colmajor` return `A X - B X diag(lambda)` after one nearest-even rounding of a 159-bit triple-product superaccumulator.
  - `sym_gev_exact_rayleigh` returns `(lambda, x^T A x, x^T B x)`.
  - `sym_gev_b_orthonormalize_colmajor` is two-pass modified Gram-Schmidt in that `B`-inner product.
  - `sym_gev_subset_refine` and `sym_gev_subset_refine_colmajor` apply a symmetrically equilibrated bordered Newton correction with Bunch-Kaufman `LDL^T` and return `GevRefineReport` (`iters_used`, `max_rel_residual`, `max_b_orth_err`, Weyl `weyl_eig_bounds`, Kato-Temple `kato_temple_bounds`, `converged`).
  - `sym_gev_subset_refine_block2_colmajor` refines `B = blkdiag(S11, S11)` (`n = 2 * nb`) from `S11`, the column-major Cholesky factor of `D_s S11 D_s`, and `d_scale`, without forming the `n x n` overlap. C11: `rgsafemath_sym_gev_subset_refine_block2_cm`. C++20: pointer and `std::span`. Fortran 2008: `sym_gev_subset_refine_block2` (`max_iters < 0` returns `ierr = 1`). Python: `sym_gev_subset_refine_block2`.
  - Bunch-Kaufman `eliminate_1x1` and `eliminate_2x2` apply a contiguous trailing axpy when the pivot column is dense, then mirror the upper triangle. A column with a structural zero keeps the sparse index update.
  - After a Newton step is accepted at scale `1`, the bordered `LDL^T` factor is reused when the new eigenvalue and the relative residual both stay within `1e-8`. A rejected chord step clears the factor and refactorizes.
  - `ogita_aishima_sygev_refine` and `ogita_aishima_sygev_refine_colmajor` are full-spectrum Ogita-Aishima refinement. Projected products use `gemm_exact_residual`. `spd_solve_refine` and `spd_solve_refine_colmajor` are equilibrated Cholesky plus that same exact residual.
  - `ExactGevError` is `Shape`, `NonFinite`, `NonPositiveOverlap`, `PivotBreakdown`, or `NotConverged`.
  - C11: `rgsafemath_sym_gev_exact_residual`, `rgsafemath_sym_gev_exact_residual_cm`, `rgsafemath_sym_gev_exact_rayleigh`, `rgsafemath_sym_gev_b_orthonormalize_cm`, `rgsafemath_sym_gev_subset_refine_cm`, `rgsafemath_ogita_aishima_sygev_refine_cm`, `rgsafemath_spd_solve_refine_cm`.
  - C++20: those entry points as pointers and `std::span`. Fortran 2008: `sym_gev_exact_residual`, `sym_gev_exact_rayleigh`, `sym_gev_b_orthonormalize`, `sym_gev_subset_refine`, `ogita_aishima_sygev_refine`, `spd_solve_refine` on column-major arrays (`sym_gev_subset_refine_block2` is the call used by `featom`). Python: the same six names, with row-major `(n, m)` arrays.
- **StackHands HPC how-to and pure-prefix guards (`docs/orgmode/howto/stackhands_hpc.org`):**
  - Documents the EESSI 2026.06 Snakemake workflow and the SHA-256 pins for `eb-local` 3.17.2, `eessi-arch-guard` 0.7.1, `eb-keep-logs` 0.7.1, `eb-staged-rebuild` 3.6.1, and `eb-stack` 0.17.1.
  - `workflow/tools.smk` and `scripts/fetch_stackhands_tools.py` install those binaries with `O_CREAT | O_EXCL | O_NOFOLLOW` and `fsync`, reject archive symlinks and path traversal, and verify SHA-256 before rules run.
  - Compute rules run `eessi-arch-guard --shell --strict` first, so exit 78 (`EX_CONFIG`) is not swallowed. Meson passes `--native-file config/eessi_no_host_cmake.ini`. `eb-local check` audits built binaries and Python extensions.

### Changed
- **Bit-exact `eig_cert` Newton path:**
  - Each iteration keeps the Rayleigh value, residual, `B x`, overlap deficit, and equilibrated residual norm and feeds that same `(x, lambda)` into the Newton step.
  - One `RefineWorkspace` owns `residual`, `ax`, `bx`, `dr`, the bordered Jacobian, the right-hand side, the step, the trial vector, `y`, and the Bunch-Kaufman index lists for every column and iteration.
  - `residual_into` and `matvec_exact` skip exact `0.0` matrix entries before `decode_f64`.
  - `quad_form` and `overlap_deficit` add the diagonal once. An off-diagonal pair with the same bits is one product with exponent `+1`. Different bits are both added, so the single rounding is unchanged.
  - `bk_solve` reads the unit-stride row of `L`. `swap_sym`, `eliminate_1x1`, and `eliminate_2x2` keep that row equal to the column.

### Fixed
- **hwloc 2.x API guard and CI probe (`hwtopo`):**
  - `HardwareTopology` loads `hwloc_get_api_version` and refuses a major version other than 2. hwloc 1.x object-type numbers differ (`HWLOC_OBJ_CORE` is 5).
  - `hwloc_topology_set_flags` takes `c_ulong`. Each `dlsym` cast asserts a pointer-sized function pointer.
  - CI installs `libhwloc15` and sets `RGSAFEMATH_REQUIRE_HWLOC=1`, so `detect` must report `TopologySource::Hwloc`. Without that variable, Linux still falls back to sysfs when libhwloc is absent.
- **OpenMPI 5 / PRRTE oversubscribe launch:**
  - CMake lowercases the `mpiexec --version` banner, `MPI_C_LIBRARY_VERSION_STRING`, `MPI_C_LIBRARIES`, and `MPIEXEC_EXECUTABLE`, then matches `open mpi`, `openmpi`, `openrte`, `prrte`, or `prte`.
  - Meson uses that banner, the executable path, and `readlink -f`.
  - A match passes `--bind-to none --oversubscribe`. The output-lattice test also sets `PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe` and `OMPI_MCA_rmaps_base_oversubscribe=1`.
- **Wave 1-9 soundness audit:**
  - Verified P0/P1 fixes from the nine-wave audit are in `siam`, `eft`, `special`, `goal_cert`, `dispatch`, `ozaki`, `cert`, `centered_crt`, `repro`, and `eig_cert`.
  - The same pass covers the C ABI, C++/Eigen, MPI, UCX, Highway, DLPack, Enzyme, PyO3, PyTorch, and JAX.

## [0.7.0] - 2026-12-18

### Added
- **Native exact GEMM, centered CRT, and commutative MPI output-lattice reduction:**
  - `gemm_exact_residual` returns the nearest-even binary64 value of exact `C - A B`, using a deferred-carry dense engine (`DeferredDense`) or a support-aware sparse panel (`SparseOuter`). `Auto` picks the cheaper of the two.
  - Selectable same-bit `exact_gemm` backends `Auto`, `BoundedLimbs`, `OutputLatticeCrt`, `OutputLatticeCrtSparseLowByte`, and `SparsePanel` share one nearest-even binary64 product (C codes 0 through 4).
  - `centered_crt_gemm_i64` returns the exact integer product. Its six center modes (`Zero`, `Fp32`, `Fp64`, `Mean`, `MeanFp32`, `MeanFp64`) change the proved radius, and they leave the integer unchanged.
  - `rgsafemath_mpi_reduce_output_lattice_residues` is a commutative modular add of packed uint8 residues. The root rounds once, after that reduction.
  - `benchmarks/results/exact_gemm_9950x.json` is the Ryzen 9 9950X receipt (`bit_exact: true` on every engine). `ExactGemmSelect::Auto` calls `output_lattice_exact_gemm`. With `std`, that plans the product and asks the process-wide `BayesianDispatcher` (`DispatchPolicy::BayesianLcb`, default `beta` 0.25) for one of `BoundedLimb`, `SparsePanel`, `OutputLatticeCrt`, or `OutputLatticeLowByte`. `dense96x768x96`: `bounded_limbs` 7.5572 ms, `gemm_exact_residual` 7.9885 ms, `auto` 8.0882 ms, `sparse_panel` 10.2825 ms, `output_lattice_crt` 11.6732 ms. `half_dense96x768x96`: `sparse_panel` 3.7947 ms, `gemm_exact_residual` 4.1515 ms, `auto` 4.9352 ms, `output_lattice_crt` 9.6654 ms, `bounded_limbs` 29.4790 ms. `sparse_lu_panel96`: `auto` 0.2175 ms is fastest, then `sparse_panel` 0.2332 ms, `gemm_exact_residual` 0.2662 ms, `bounded_limbs` 0.7812 ms, `output_lattice_crt` 5.3951 ms.
- **`HardwareTopology` and online `BayesianDispatcher`:**
  - `HardwareTopology::detect` is process-wide (`std`). It `dlopen`s `libhwloc` and reads object counts through `hwloc_get_type_depth` and `hwloc_get_nbobjs_by_depth`. Cache sizes come from sysfs, so the probe does not depend on the `hwloc_obj` layout. If hwloc is absent, the same snapshot is filled from sysfs and `available_parallelism`. `no_std`, and a failed probe, use `compile_time_default` (`TopologySource::CompileTime`). `runtime_cpu_profile` then selects the Zen 5 AVX-512, AVX2, NEON, or portable tile from the detected ISA, not from `-C target-cpu`.
  - `BayesianDispatcher` policies are `AnalyticalOnly` (also the `no_std` score), `BayesianLcb { beta }` (process default `beta` 0.25), and `Thompson { seed }`. The reward is `ln(elapsed_ns)`. Each of the four arms keeps a 6-coefficient Gaussian posterior and applies one rank-1 Sherman-Morrison update. The context is `[1, ln(1+mnk), ln(1+active), ln(1+bit width), ln(1+channels), ln(1+bytes/L2)]`, and L2 comes from `HardwareTopology`. An LCB arm whose posterior mean is more than `ln(1.8)` worse than the best mean is not explored. `no_std` `ExactGemmSelect::Auto` skips the bandit and uses `OutputLatticePlan::recommended_backend`.
  - C11: `rgsafemath_hardware_topology` (`source` 0 `compile_time`, 1 `sysfs`, 2 `hwloc`; `simd_flags` bit0 avx512f, bit1 avx512vnni, bit2 avx2, bit3 fma, bit4 neon), `rgsafemath_dispatcher_reset`, and `rgsafemath_dispatcher_set_policy` (0 analytical, 1 bayesian LCB, 2 Thompson with seed `0x5A17C0DE`; a non-finite or negative `beta` is rejected). Python: `hardware_topology`, `dispatcher_stats`, `dispatcher_reset`, and `dispatcher_set_policy` (`analytical` or `analytical_only`, `bayesian_lcb` or `lcb`, `thompson`; `beta` defaults to 0.25; Thompson uses the same seed).
- **Opt-in `OrderedF64` logical order and `RGO1` wire format:**
  - Logical indices fix the balanced-tree pairing. The little-endian `RGO1` buffer is the Rust, C11, C++20, and Python partial state. Each node rounds once, nearest even.
- **Goal-certified coarse Ozaki-II Cholesky preconditioner and RTX 5070 GPRidge:**
  - `goal_cert_gp_posterior` encloses a GP posterior mean and variance by a sharp Loewner interval when `K` is bounded below by a positive diagonal floor. A coarse Ozaki-II Cholesky factor is one allowed preconditioner. The residual is `gemm_exact_residual`. Grams use `repro_dot`.
  - `goal_cert_pcg_refine` runs PCG only on columns that still miss `(tau_mu, tau_var)` and stops by the same rule. A non-positive coarse pivot returns before PCG.
  - `benchmarks/results/gpridge_e2e_rtx5070.json` and `benchmarks/results/gpridge_e2e_n8192_rtx5070.json` are the DD-verified RTX 5070 (`sm_120`, CUDA 13.4, 14 right-hand sides) end-to-end comparisons against cuSOLVER FP64 and RIKEN GEMMul8 at `N = 1040`, `2048`, `4096`, and `8192`. All 52 method rows return `info` 0 and `mean_err_within_half: true`, including `goal_cert_s8` at every size. Certified Cauchy-Schwarz scaling tightened Q16.112 `s = 12` `max_mean_err` to `5.864e-13`, `2.022e-13`, `7.371e-12`, and `1.157e-12`. Against the previous `N = 1040`, `2048`, and `4096` receipt (`2.865e-11`, `1.322e-11`, `6.325e-10`) that is 49x-86x. At `N = 8192`, Q16.112 `s = 14` is 167.360 ms with `max_mean_err` `1.575e-15`, against GEMMul8 `s = 14` fast 189.884 ms (`1.131e-14`) and accurate 197.231 ms (`1.270e-14`), and 2.76x faster than cuSOLVER FP64 at 461.251 ms. `goal_cert_crt_pcg` at `N = 8192` is 161.415 ms, ahead of Q16.112 `s = 14` and every GEMMul8 setting (`s = 12` fast 175.232 ms, `s = 12` accurate 182.560 ms, `s = 14` fast 189.884 ms, `s = 14` accurate 197.231 ms). At `N = 4096` the same four end-to-end times are 39.139 ms, 39.877 ms, 40.739 ms, and 41.470 ms.
- **Row-batched JAX XLA FFI and zero-silent-host-copy PyTorch:**
  - `rgsafemath.jax_ops` is a drop-in row-batched XLA FFI (`axis`, `keepdims`, `jit`, nested `vmap`, `grad`). `mode="repro"` and `mode="accurate"` require strict `float64` on CPU and CUDA. CUDA handlers in `integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu` stay on the XLA platform stream.
  - PyTorch raises `DeviceContractError` for a device with no native kernel. `register_cuda_ops` loads the CUDA kernels in `integrations/gpu_ozaki/rgsafemath_cuda_ops.cu`. CPU tensors use DLPack. Live RTX 5070 checks: JAX CUDA XLA FFI 6 passed and 0 skipped on CUDA 13.4 and JAX 0.12.1, and PyTorch CUDA zero-host-copy 4 passed.
- **Offline correctness-gated Kernel Tuner autotuning (`integrations/autotune/`):**
  - A tile is timed only after its oracle passes, and a deliberately lossy kernel is rejected. `emit_profiles.py` writes compile-time `tuned_profiles`.
  - `benchmarks/results/autotune_cpu_9950x.json` is the Ryzen 9 9950X AVX-512F sweep (`avx512f` true, lossy control rejected). On the largest measured length, `sum2` is 6.18x and `dot2` is 2.29x versus the untuned tile. The verified CPU `ozaki2_crt` tile (`m = n = 96`, `k = 256`, `s = 14`) is 1.38x. `ZEN5_AVX512_PROFILE` stores that measurement (`sum2` unroll 32 / prefetch 256, `dot2` unroll 32 / prefetch 128, Ozaki `MR = 6`, `NR = 16`, `KC = 256`).
  - `benchmarks/results/autotune_gpu_rtx5070.json` is the RTX 5070 (`sm_120`) Kernel Tuner sweep (lossy negative control rejected). The Ozaki-II CRT GPU kernel (`s = 14`, `128x128x256`) has 81 verified profiles. The winning tile is `(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)` at `0.724 ms`. The GPU `ReproAcc` 67-limb reduction (`N = 65536`) has 24 verified profiles. The winning config is `(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)` at `0.0487 ms`, bit-exact with CPU `repro_sum`. `RTX5070_SM120_PROFILE` in `tuned_profiles.rs` stores both winning configs.
- **NVRTC runtime JIT, GPU Bayesian bandit, and CUB `gpu_to_gpu` baseline (`integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp`):**
  - `rgsm::nvrtc_jit::NvrtcJit` specializes three kernels through NVRTC: Q16.112 panel quantize (`rgsm_jit_q112_quantize`), the Q16.112 CRT epilogue (`rgsm_jit_q112_crt_epilogue`), and the 67-limb `ReproAcc` row sum (`rgsm_jit_repro_sum_rows`). Block size, items per thread, and the accumulation stage are baked into PTX immediates. `FetchMode::PreferCache` reuses a process map or the disk cache at `$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx` (otherwise `/tmp/rgsafemath_nvrtc_cache`). `FetchMode::ForceNvrtc` compiles again. Host tables and `GpuBayesianBandit` still compile when `RGSM_NVRTC_JIT_NO_CUDA` is set; loading PTX needs `libnvrtc` and the CUDA driver.
  - `GpuBayesianBandit` has 18 arms: block sizes 128, 256, and 512, items per thread 4, 8, and 16, and stage strategy 0 or 1. The context is `[1, ln(1+rows), ln(1+width), ln(1+rows*width)]`. The reward is `ln(elapsed_ms * 1e6)`. `select` is linear lower confidence bound with `beta = 1`. An unpulled arm scores LCB `-1e300`, so the first pass tries every arm once. The default arm is block 256, items 4, stage 0.
  - `benchmarks/results/gpu_nvrtc_cub_rtx5070.json` is the RTX 5070 (`sm_120`, CUDA runtime 13.4, `fmad` false) receipt. Warm JIT quantize is 1.83x-1.89x faster than AOT at `s = 8, 10, 12, 14` (`jit_quantize_ms` 0.0396800004, 0.0500160009, 0.0566719994, 0.067776002 versus `aot_quantize_ms` 0.0733439997, 0.0916799977, 0.107136004, 0.128000006) and the CRT epilogue is 1.09x-1.16x faster (`jit_crt_ms` 0.254496008, 0.311392009, 0.360159993, 0.416703999 versus `aot_crt_ms` 0.296416014, 0.350239992, 0.398048013, 0.453664005), with 0 quantize and CRT mismatches. GPU bandit `speedup_vs_default` is 1.87161725, 2.67281104, and 3.49229811 on `(rows, width)` `(1, 1000000)`, `(256, 4096)`, and `(4096, 256)`, with 0 mismatches. NVIDIA CCCL/CUB `cub::DeviceReduce::Sum` under `cuda::execution::determinism::gpu_to_gpu` returns `0x0000000000000000` and `cub_max_abs_err` `1e+16` on adversarial cancellation at `n = 100000`, `1000000`, and `10000000`. GPU `ReproAcc` stays at 0 ULP and is order-invariant on forward, reversed, and permuted inputs for uniform and adversarial streams.

### Changed
- **Full-exponent `repro_dot` fallback and single-pass mixed-exponent `ReproAcc`:**
  - Ordinary finite products stay on `two_prod` plus `ReproAcc`. Products that underflow or overflow the binary64 product, including cancelling overflow, use a lazy exact base-`2^-2148` accumulator, then one nearest-even rounding. Any NaN is the canonical quiet NaN `0x7ff8000000000000`.
  - With `std`, `ReproAcc::add_slice` runs an adaptive AVX-512F 2-limb signed-mantissa fast path for same-limb streams and automatically hands mixed-exponent streams (`>= 2048` remaining elements after 4 mixed vectors) to the 4096-bucket `xsum_large`-parity pass. On Ryzen 9 9950X (`benchmarks/results/xsum_parity_9950x.json`, `N = 1000000`, one thread, best of 15, Snakemake Slurm job 49952, 2026-12-18) `bit_exact` is true on all five distributions, and the fast path beats both `xsum_large` and `xsum_small`. Versus `xsum_large`: `uniform_0_1` 0.1123 ms vs 0.9064 ms (8.07x), `narrow_signed` 0.1137 ms vs 0.6091 ms (5.36x), `wide_mixed_exp_500` 0.4333 ms vs 0.4357 ms, `wide_mixed_exp_1000` 0.4496 ms vs 0.4550 ms, and `adversarial_cancel` 0.4921 ms vs 0.4983 ms. The matching `xsum_small` times are 1.2144 ms, 1.1987 ms, 1.3922 ms, 1.3721 ms, and 1.5239 ms (3.05x-10.81x).
- **Reproducible Snakemake + StackHands (EESSI 2026.06) + Slurm HPC verification workflow (`workflow/Snakefile`, `workflow/tools.smk`, `config/hpc.yaml`, `config/stackhands-tools.yaml`, `profiles/{terra,snellius,elja}/config.yaml`):**
  - Added a Snakemake + `snakemake-executor-plugin-slurm` + StackHands (`eb-local dev --pure --strict` on EESSI 2026.06, zero conda-forge) workflow covering workspace lint/docs/tests, Meson/CMake/C/C++ ASan+UBSan ABI verification, Python wheel/pytest/mypy/wire-bridge tests, `exact_gemm` benchmarks, paired ABBA `repro_sum` regression gates against `v0.6.0` (`1.51x-3.70x` speedup across all 12 cases), and `xsum` parity benchmarks.
- **Inlining-safe C++20 FP-contraction guard (`include/rgsafemath.hpp`) and OpenMPI 5 PRRTE support (`CMakeLists.txt`, `meson.build`):**
  - Replaced file-scope `#pragma STDC FP_CONTRACT OFF` / `#pragma clang fp contract(off)` and GCC `__attribute__((optimize("fp-contract=off")))` in `include/rgsafemath.hpp` with function-scoped `#pragma clang fp contract(off)` and a zero-instruction register value barrier (`detail::round_barrier`), preventing pragma leakage into consumer translation units and restoring `-O3` inlining under GCC.
  - Added `PRRTE`/`PRTE` detection alongside `Open MPI` in `CMakeLists.txt` and `meson.build` so `mpiexec --oversubscribe` is passed under OpenMPI 5 PRRTE runners.
- **Tight 1-ULP finite binary64 `Interval` arithmetic:**
  - Finite `+`, `-`, `*`, `div_scalar`, and `square` each move an endpoint by at most 1 ULP, outward, on AVX-512F embedded rounding, on the portable residual, and on `no_std`.
  - `benchmarks/results/interval_tight_9950x.json` records 82064 passing exact rational oracle cases on a Ryzen 9 9950X across 5 builds: AVX-512F embedded rounding, portable and `no_std` Dekker residuals, and portable and `no_std` FMA intrinsics.

## [0.6.0] - 2026-12-17

### Added
- **Single-source `cogapp` + Cocogitto release engineering (`ci/version/`, `scripts/set-version.sh`, `cog.toml`, `docs/render_llms.py`):**
  - Derived every version copy (`pyproject.toml`, `meson.build`, `CMakeLists.txt`, `fortran/fpm.toml`, `pixi.toml`, `CITATION.cff`, `include/rgsafemath_version.h`, `docs/Doxyfile`, `branding/logo/og-card.svg`, `codemeta.json`, `.zenodo.json`, `docs/ford.md`, `Cargo.lock`, `crates/rgsafemath-python/Cargo.toml`, `docs/orgmode/index.org`, `docs/orgmode/tutorials/getting_started_rust.org`, `docs/llms.txt`, `docs/llms-full.txt`, and `docs/source/_static/og-card.png`) from `[workspace.package].version` in `Cargo.toml`, verified by `scripts/set-version.sh --check` in CI and Cocogitto hooks.
  - Replaced hardcoded version strings in `docs/conf.py`, `docs/source/_templates/partials/extra-head.html`, `crates/rgsafemath-capi/src/lib.rs` (`rgsafemath_abi_version()` via compile-time `CARGO_PKG_VERSION_*`), and `crates/rgsafemath-python/src/lib.rs` (`__version__ = env!("CARGO_PKG_VERSION")`).
- **Full Python v0.6 API parity, PEP 561 static typing, and GIL release (`crates/rgsafemath-python/`, `python/rgsafemath/`):**
  - Exposed all batched SIMD slice kernels (`exp_certified_slice`, `erfcx_certified_slice`, `phi1_certified_slice`, `phi2_certified_slice`, `sinpi_certified_slice`, `cospi_certified_slice`, `sincospi_certified`, `sincospi_certified_slice`, `sinhc_pair_certified`) with NumPy shape preservation, and all Kahan/SIAM numerical safety primitives (`ldexp_f64`, `atan2_certified`, `asin_certified`, `acos_certified`, `blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `asinc_certified`, `asinc_deriv_certified`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_stats`, `chan_merge`, `ruiz_equilibrate`, `solve_quadratic_real`, `kahan_triangle_area`, `comp_horner`, `comp_clenshaw`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`).
  - Added `ruiz_equilibrate_with_iters` in `rgsafemath-core` to return exact equilibration pass counts without extra allocations.
  - Released the Python GIL via `Python::allow_threads` across all array, matrix, slice, half-precision, DLPack, and SIAM kernels, shipped PEP 561 `py.typed` + complete `__init__.pyi` stubs (85 exported symbols), and vectorized `torch_ops.erfcx_op` over `erfcx_certified_slice`.
- **Full C++20 API parity (`include/rgsafemath.hpp`):**
  - Added pointer and C++20 `std::span` overloads for `abi_version`, `unit_roundoff`, `sum_k`, `dot_k`, `dot2_dekker`, `one_minus_sum`, `repro_sum`, `repro_dot`, `log_sum_exp_certified`, `sincospi_certified`, `sinhc_pair_certified`, all batched SIMD slices, and all Kahan/SIAM primitives (`WelfordPopResult`, `ClenshawResult`, `GivensRotation`, `std::optional` `solve_quadratic_real`), with expanded C11 and C++20 ASan/UBSan test suites.
- **5-platform PyPI CI/CD with isolated smoke testing, OIDC crates.io publishing, and multi-arch C ABI release archives:**
  - Upgraded `.github/workflows/pypi.yml` to build wheels on Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x64`) plus sdist, smoke-test wheels and sdist in clean virtual environments with no repo checkout, and publish via OIDC or token with `skip-existing`.
  - Upgraded `.github/workflows/publish.yml` with OIDC token exchange + fallback, version-tag verification, and bounded crates.io API visibility polling between `rgsafemath-core` and `rgsafemath-capi`.
  - Upgraded `.github/workflows/release.yml` to build `linux-x86_64`, `linux-aarch64`, and `macos-arm64` C ABI tarballs (static + shared libs, headers, generated `rgsafemath.pc`) with `SHA256SUMS.txt`.
  - Upgraded `.github/workflows/ci.yml` with `version-and-hygiene` (`set-version.sh --check`, workspace + Python rustfmt/clippy, `cargo package --locked -p rgsafemath-core`) and Python 3.10/3.12/3.14 testing.

### Fixed
- **Safety, ABI, CI, and documentation hardening:**
  - Synchronized root `Cargo.lock` deterministically during version bumps without re-resolving transitive dependencies, validated `[workspace.dependencies].rgsafemath-core.version` and exported `.rst` files in `set-version.sh --check`, and supported SemVer prerelease suffixes cleanly across CMake, FORD, and Org metadata.
  - Permitted empty `(NULL, 0)` slices in `rgsafemath_welford_variance_pop`, added `RGSAFEMATH_NO_CONTRACT` to inline `two_prod_fma_inline` and `Sum2::add_prod` in `include/rgsafemath.hpp`, and added pre-GIL-release bounds checks to Python `csr_dot2_residual`.
  - Fixed macOS `librgsafemath.dylib` `install_name` (`@rpath/librgsafemath.dylib`) in release archives, eliminated double Rust/PyO3 rebuilds in `ci.yml` and `docs.yml`, added `graphviz` to `docs.yml` for Doxygen call graphs, removed the unsupported free-threading Trove classifier from `pyproject.toml`, and fixed `rgsafemath_ucx_reduce_repro_am` references in `include/rgsafemath_ucx.h` and `docs/llms*.txt`.
  - Fixed GCC FP-contraction attribute syntax (`optimize("fp-contract=off")`) in `include/rgsafemath_eigen.hpp` and `docs/orgmode/howto/fp_contraction_guards.org`, fixed `-lrgsafemath` / `librgsafemath.so` references in HPC/ML docs, switched `README.md` logos to absolute raw GitHub URLs with shields.io badges, removed duplicate `.snapper.toml`, and aligned `meerkat.toml` crate names (`rgsafemath-core`, `rgsafemath-capi`).

## [0.5.3] - 2026-12-17

### Fixed
- **Meson static subproject linking & offline vendored builds:**
  - Switched `rgsafemath_dep` in `meson.build` from `link_with: rgsafemath_lib` to `link_args: [rgsafemath_lib.full_path()]` with a generated `rgsafemath_built.h` stamp header (and Windows `rgsafemath.lib` support), fixing Meson static-library subproject consumers (`link_whole` rejects `custom_target`).
  - Updated `scripts/meson_cargo_build.py` to invoke Cargo with `cwd=manifest_dir` and auto-detect `.cargo/config.toml` `vendored-sources` for offline tarball builds, and tracked root `Cargo.lock`.

## [0.5.2] - 2026-12-17

### Fixed
- **Lockstep release metadata & crates.io publish ordering:**
  - Extended `scripts/set-version.sh` to synchronize `Cargo.toml` (`[workspace.package]` and `[workspace.dependencies].rgsafemath-core`), `crates/rgsafemath-python/Cargo.toml`, `include/rgsafemath_version.h`, `crates/rgsafemath-capi/src/lib.rs`, `meson.build`, `fortran/fpm.toml`, `pyproject.toml`, and `CITATION.cff` together on every Cocogitto bump.
  - Added crates.io index propagation delay between publishing `rgsafemath-core` and `rgsafemath-capi` in `.github/workflows/publish.yml`.

## [0.5.1] - 2026-12-17

### Added
- **Zero-FP64-loop `Q16.112` fixed-point Barrett39 CRT engine (`integrations/gpu_ozaki/`):**
  - Eliminates FP64 instructions, hardware integer division/modulo, and `rint` inside the CRT `r`-loop via 128-bit signed fixed-point (`int64_t acc_hi`, `uint64_t acc_lo`) + 39-bit Barrett reduction (`__umul64hi`, `__clzll`), with exact IEEE-754 bit-extraction quantization (`pow2_mod`) preventing `int64` overflow up to `s = 24` (106-bit double-double).
  - Verified **0-bit identical** 64-bit FNV-1a digests across **8 architectures & 3 silicon vendors** (17 GEMM/DD configs, `0xdb1720b8bed34421` at `N=8192, s=14`; `0x7bf769ef7faaf5a5` at `N=1024, s=24`): NVIDIA H100 (`50.26-67.26 TF/s`, `210.7 GFLOP/J`, `1.78x` DD), L40S (`22.0-27.7x`, `35.0x` DD), A100 (`1.09-1.44x`, `2.69x` DD), RTX 5070 (`30.6-41.3x`, `16.9x` GFLOP/J, `54.2x` DD), TITAN RTX (`15.7-20.7x`, `44.8x` DD), AMD Instinct MI210 (`INT8 MFMA`/HIP, `8.88-10.35 TF/s`, `1.64x` DD), Intel Xeon Emerald Rapids AMX (`_tile_dpbssd`, `1.59-1.73x`), and AMD Ryzen 9 9950X Zen 5 AVX-512 VNNI (`_mm512_dpbusd_epi32`, `1.41x`).
- **Overflow/underflow-free Cauchy-Schwarz `L2` scaling & Kahan failure-mode guards:**
  - Exponent-shifted `uint64` + FP32 `__fmaf_rn` scaling recovers `+8.59` bits dynamic range (`16.6x` error reduction at `s=12`) while remaining exact on `1e200 * 1e-200` and subnormal `1e-315 * 1e305`.
  - Exact `kScaleNonFinite` `NaN`/Inf fallback, single-pass directed rounding (`RN`/`RD`/`RU`/`RZ`) + outward-rounded `[C_lo, C_hi]` interval enclosures, and 2-slice hybrid Ozaki-I + `Q16.112` Ozaki-II split defeating 59-bit intra-row dynamic-range spread.
- **GPU-resident blocked Cholesky (`integrations/gpridge/`):**
  - Lowers trailing SYRK and panel TRSM onto INT8 MMA + fused lower-triangle `Q16.112` CRT with explicit non-contracted FP64 `64x64` diagonal panels (`__shfl_down_sync` warp trees): `146.31 ms` (`3.17x` vs cuSOLVER FP64) at `s=14` and `131.60 ms` (`3.53x`) at `s=12` for `N=8192` `SexpatCF` `1/r` GP covariance on RTX 5070, with 0-bit identical `L` and `alpha` digests across Blackwell (`sm_120`) and Ampere (`sm_80`).
- **Kahan & SIAM scalar numerical safety primitives (`crates/rgsafemath-core/src/siam.rs` + C11 ABI):**
  - 256-bit MPFR-verified `solve_quadratic_real`, `kahan_triangle_area`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `welford_stats`/`chan_merge`, `comp_horner`, `log1mexp`, `log_sinh_positive`, `blue_norm2`, `ruiz_equilibrate`, `robust_complex_div`, `safe_givens`, and `mgs2_reorthogonalize`.
- **Brand identity, redesigned documentation, and live Antics public share dashboard:**
  - Added vector brand marks (`branding/logo/`), OpenGraph preview card (`og-card.png`), dedicated `explanation/ozaki_and_hardware.org` FAQ & hardware-instruction matrix, redesigned Shibuya landing page & `custom.css`, and live Antics registration + public share token in `meerkat.toml`.
- **Allocation-free `ozaki2_dot`, packed `ozaki2_gemm_into`, and small-window `repro_sum`:**
  - Added compile-time `CRT_PREFIX` tables, heap-free `ozaki2_dot` and `ozaki2_gemm_into`, exact `i128` chunk accumulation with ties-to-even `round_to_i64_finite`, and packed AVX2 4x8 modular microkernels; fixed `col_scale` symmetry (`col_max` seeded at `0.0`) and clamped `pow2_ceil_scale` at biased exponent `SIGMA = 53` (`2^-970`) for subnormal safety.
  - Added O(1) 3-limb bit extraction in `ReproAcc::finalize` and a 9-limb stack fast path (`repro_sum_small_window`) for small slices (`2..=32` elements).
- **AVX2+FMA 4-wide SIMD slices, `sincospi`, Sollya `sinhc_pair`, and `comp_clenshaw`:**
  - Added runtime-dispatched AVX2+FMA 4-wide SIMD kernels alongside AVX-512F 8-wide paths in `exp_certified_slice`, `sinpi_certified_slice`, `cospi_certified_slice`, `erfcx_certified_slice`, `phi1_certified_slice`, and `phi2_certified_slice`.
  - Added fused `sincospi_certified` / `sincospi_certified_slice`, Sollya 8.0 certified `sinhc_pair_certified` (`sinh(x)/x` and `(x*cosh(x) - sinh(x))/x^3`, overflow-safe for `|x| > 700`), and compensated Chebyshev `comp_clenshaw` with forward error bound across Rust, C11 ABI (`rgsafemath_sincospi`, `rgsafemath_sincospi_slice`, `rgsafemath_sinhc_pair`, `rgsafemath_comp_clenshaw`), and Fortran 2008.
- **Fortran 2008 v0.5.1 parity and Meson subproject embedding:**
  - Exposed the full v0.5.1 slice, special, reproducible, and Kahan/SIAM API in `fortran/src/rgsafemath_ffi.f90` and `fortran/src/rgsafemath.f90` (`exp_certified_slice`, `sinpi_certified_slice`, `cospi_certified_slice`, `sincospi_certified`, `sincospi_certified_slice`, `phi1_certified_slice`, `phi2_certified_slice`, `erfcx_certified_slice`, `sinhc_pair_certified`, `comp_horner`, `comp_clenshaw`, `blue_norm2`, `safe_givens`, `repro_sum`, `repro_dot`, `fast_acc_sum`, `fab_sum`, `solve_quadratic_real`, `log1mexp`, `log_sinh_positive`, `ln1p_certified`, `log_sum_exp_certified`).
  - Aligned C ABI version macros (`include/rgsafemath_version.h`, `rgsafemath_abi_version()`), Meson project version, and `fortran/fpm.toml` to `0.5.1`; exported PIC `rgsafemath_f90_dep` via `meson.override_dependency('rgsafemath_f90', ...)`; added `-Dwith_par=false` (`--no-default-features`) and `--offline` / `CARGO_NET_OFFLINE` support; guarded `include/rgsafemath.hpp` FP-contraction pragmas/attributes for clean GCC and Clang `-Werror` builds.
  - Harmonized repository standards (`.editorconfig`, `SECURITY.md`, `cog.toml`, `rustfmt.toml`, `deny.toml`, workflow `permissions: contents: read`).

## [0.5.0] - 2026-12-15

### Added
- Initial multi-vendor `Q16.112` Ozaki Scheme II CUDA/HIP and Intel AMX backends, Cauchy-Schwarz `L2` error certificate, `s=24` double-double GEMM, ill-conditioned SPD Gram survival proof, and `gpridge` `TrainingProductApi` v1 plugin.

## [0.4.0] - 2026-12-15

### Added
- **Portable multi-ISA SIMD via Google Highway (`include/rgsafemath_highway.h`, `integrations/highway/`):**
  - Single target-agnostic C++17 implementation (`HWY_DYNAMIC_DISPATCH`, compiled with `-ffp-contract=off`) automatically targeting SSE4, AVX2, AVX-512, AVX3_ZEN4, AArch64 NEON, SVE/SVE2, RISC-V RVV, WASM SIMD128, and scalar without hand-written per-ISA intrinsics.
  - Exposes `rgsafemath_hwy_target_name`, `sum2`, `dot2`, `erfcx_slice`, `exp_slice`, `phi1_slice`, `phi2_slice`, and `log_sum_exp` via optional CMake (`-DRGSAFEMATH_WITH_HIGHWAY=ON`) and Meson (`-Dwith_highway=auto`) targets.
  - Verified on AMD Ryzen 9 9950X (`AVX3_ZEN4`): `0 ULP` vs certified Rust kernels on `erfcx`, `phi1`, `sum2`, `dot2`, and `log_sum_exp` (`<= 1 ULP` on `exp` and `phi2`), achieving `0.26 ns/call` (`phi1`), `0.84 ns/call` (`exp`), `1.78 ns/elem` (`log_sum_exp`), and `11.6 ns/call` (`erfcx`).
- **Batched 8-wide AVX-512F / 4-wide AVX2+FMA special & elementary slice kernels:**
  - Added `exp_certified_slice`, `erfcx_certified_slice`, `phi1_certified_slice`, `phi2_certified_slice`, `sinpi_certified_slice`, `cospi_certified_slice` across Rust, C11 ABI (`rgsafemath_*_slice`), and JAX XLA FFI (`integrations/jax_ffi/rgsafemath_jax_ffi.cpp`).
  - Speedups on AMD Ryzen 9 9950X (`N = 1,024`): `exp` **10.6x** (`1.30 ns/call`), `erfcx` **6.5x** (`11.45 ns/call`, **~22,000x faster than MPFR-106**), `phi2` **6.2x** (`0.42 ns/call`), `phi1` **5.6x** (`0.42 ns/call`), `sinpi`/`cospi` **3.7--3.8x** (`1.32--1.39 ns/call`), and `log_sum_exp_certified` **2.36x** (`3.14 ns/elem`).
- **Documentation & adoption infrastructure (`https://rgsafemath.rgoswami.me`):**
  - Integrated `sphinx-ookcite` (`docs/orgmode/citation.org`), Meerkat weekly adoption tracking (`meerkat.toml`, `citations.toml`, `docs/orgmode/stats.org`, `.github/workflows/update_stats.yml`), Antics analytics + badges, and structured OpenGraph / JSON-LD metadata.

### Changed
- **SIMD-accelerated `ReproAcc` (`repro_sum`, `repro_dot`):**
  - Replaced branchy 128-bit shifts with branchless 64-bit limb accumulation, chunked normalization, and runtime-dispatched AVX-512F 8-wide / AVX2 4-wide accumulation: **2.00 Gelem/s** (`32.70 us` at `N = 65,536`, **8x faster** than scalar `ReproAcc` and faster than uncompensated 53-bit scalar summation while staying 100% bit-exact).
- **Vectorized 6-prime `ozaki2_gemm`:**
  - Replaced 4 x 31-bit `u128` scalar GEMM with 6 x 21-bit primes, `i64` scaling, AVX-512F 4x16 / AVX2 4x8 `vpmuludq` microkernels, and division-free CRT reconstruction: **1.65 ms** at `n = 128` (**131x faster than GNU MPFR-106**, down from `3.73 ms`, with zero error).

## [0.3.0] - 2026-12-15

### Added
- **Bit-exact, rank-invariant `ReproAcc` (`repro`, 100% `no_std`, `#[repr(C)]`, 552 bytes, zero heap):**
  - Signed radix-$2^{32}$ superaccumulator (`[i64; 67]`) covering the full IEEE 754 `binary64` exponent range (`[-1074, 1023]`) with associative, commutative `.merge()` and exact round-to-nearest-even `.finalize()`.
  - Eliminates OpenMP / Rayon / MPI rank-indeterminism: identical 64-bit IEEE 754 output across arbitrary rank counts (`P = 1..16`), reduction trees, and input permutations (`repro_sum`, `repro_dot`, `rgsafemath_repro_acc_*` C11 `MPI_Op` callbacks).
- **Zero-dependency `no_std` IEEE 754 `f16` (`binary16`) & `bf16` (`bfloat16`) kernels (`half`):**
  - Exhaustively verified across all 65,536 `f16` and 65,536 `bf16` bit patterns (including subnormals, signed zeros, infinities, NaNs).
  - Overflow-free compensated and rank-invariant reductions (`sum_f16_certified`, `sum_bf16_certified`, `repro_sum_f16`, `repro_sum_bf16`, `dot_f16_certified`, `dot_bf16_certified`) and mixed-precision certified GEMM (`gemm_f16_certified`, `gemm_bf16_certified`).
- **First-class C++20 Eigen3 integration (`include/rgsafemath_eigen.hpp`):**
  - Zero-heap, 16-byte aligned, trivially-copyable `rgsafemath::dd64` (106-bit double-double) and outward-rounded `rgsafemath::Interval` custom scalars with `Eigen::NumTraits`, `Eigen::ScalarBinaryOpTraits`, and zero-copy Eigen matrix/vector adapters (`sum2`, `dot2`, `repro_sum`, `ozaki2_gemm`).
- **Zero-copy DLPack interoperability (`include/rgsafemath_dlpack.h` + C11 ABI + Python `__dlpack__`):**
  - Native `DLTensor` / `DLManagedTensor` C11 entry points (`rgsafemath_dlpack_sum2`, `rgsafemath_dlpack_repro_sum`, `rgsafemath_dlpack_dot2`) and Python `dlpack_sum2`, `dlpack_repro_sum`, `dlpack_dot2` accepting PyTorch, JAX, CuPy, and NumPy `__dlpack__` CPU tensors (`float64`, `float32`, `float16`, `bfloat16`) with zero copies.
- **Systems, HPC Transport, Compiler/AD, RPC & ML Graph Drop-In Integrations:**
  - **MPI & Zero-Code-Change `LD_PRELOAD` PMPI (`include/rgsafemath_mpi.h`, `src_mpi/rgsafemath_pmpi.c`):** Reusable `rgsafemath_mpi_context_t` (`MPI_Datatype`/`MPI_Op`) collectives plus `librgsafemath_pmpi.so` intercepting `MPI_Allreduce`/`MPI_Reduce(..., MPI_DOUBLE, MPI_SUM, ...)` (including `MPI_IN_PLACE`).
  - **Direct UCX UCP Collectives (`include/rgsafemath_ucx.h`):** Recursive-doubling tag-matched (`ucp_tag_send_nbx`/`ucp_tag_recv_nbx`) and inline Active-Message (`ucp_am_send_nbx`) reproducible collectives directly over UCX UCP (`all_transports_bit_exact` across $P=1,2,3,4,7,8,16$).
  - **Cap'n Proto Wire & RPC Schema (`schemas/rgsafemath.capnp`, `integrations/capnp/`):** Zero-copy 576-byte `ReproAccFrame`, `CertifiedMatrix`, `ErrorCertificate`, and `SafeMathService` RPC interface (`161.5 ns/merge`).
  - **MLIR Lowering & Enzyme LLVM AD (`integrations/mlir/`, `include/rgsafemath_enzyme.h`, `integrations/enzyme/`):** Verified MLIR (`scf`/`math`/`memref` -> LLVM IR) lowering and Enzyme forward/reverse-mode custom derivative rules (`erfcx`, `lambert_w0`, `phi1`, `repro_sum`, `sum2`, `dot2`, `log_sum_exp`; `1.79e-16` relative gradient error at $x=10^6$).
  - **PyTorch & JAX Graph Integrations (`python/rgsafemath/torch_ops.py`, `python/rgsafemath/jax_ops.py`, `integrations/jax_ffi/`):** First-class `torch.library` custom ops (`torch.compile(fullgraph=True)` + `autograd`) and native zero-Python-overhead JAX XLA FFI (`jax.ffi` + `jax.jit`/`grad`/`vmap`), achieving cross-framework bit-exact graph reductions and `sum2` faster than `jnp.sum` inside `jax.jit`.

## [0.2.0] - 2026-12-14

### Added
- `rgsafemath_core::special` (100% `no_std`, zero `libm` dependency, exposed across Rust, C11, C++20, Fortran 2008, and Python):
  - **Single-branch, pole-free Mobius `(11, 11)` rational minimax `erfcx_certified(x)`** on `t = (x - 3) / (x + 3) in [-1, 1]` derived with Chebyshev-Lawson rational minimax & Trefethen AAA comparison (`exact_rel <= 1.085e-18`, `min Q(t) = 0.9014`, compiled-binary audit `0.5074 ULP` over 7,001 points on `[0, 1e150]`, `74.7 ns/call` on Ryzen 9 9950X).
  - **Subnormal-exact `erfc_certified(x)` and `erf_certified(x)`** via exact `two_prod_fma(x, x)` splitting + unscaled `exp_dd_unscaled` + Boldo-Melquiond round-to-odd scaling (`0.618 ULP` all the way to the subnormal cliff `x = 27.25`; Sollya 8.0 degree-19 odd `erf` polynomial on `[-0.5, 0.5]`, `0.742 ULP`).
  - **Branch-point-compensated `lambert_w0_certified(z)` and `lambert_wm1_certified(z)`** with 106-bit EFT `2(e*z + 1)` distance + 19-term Corless-Knuth Puiseux expansion + 106-bit DD-residual Halley polish (`0.509 ULP` for `W_0`, `0.941 ULP` for `W_{-1}` down to `-1e-300`).
  - **Kassam-Trefethen (2005) `phi1_certified(x)` and `phi2_certified(x)`** using Sollya 8.0 `fpminimax` degree-12 polynomials on `[-0.5, 0.5]` + 106-bit DD division (`0.516 ULP` / `0.512 ULP`, `2.37 ns/call` / `2.62 ns/call`).
  - **IEEE 754-2019 `sinpi_certified(x)` and `cospi_certified(x)`** with exact range reduction and Sollya 8.0 `fpminimax` (`0.605 ULP`, exact `0.0` at every integer / half-integer, `5.13 ns/call` / `4.97 ns/call`).
  - **Blanchard-Higham-Higham (2021) `log_add_exp_certified(a, b)` and `log_sum_exp_certified(&[f64])`** (`0.500 ULP` correctly rounded for pairs; `7.39 ns/elem` at `N = 1024`).
- Reproducible certification scripts under `scripts/certify/` (`erfcx_mobius_certify.py`, `aaa_sollya_derive.py`, `lambert_w_derive.py`, `special_minimax.sollya`, `audit_v020_binary_ulp.py`, and machine-readable JSON certificates).

### Changed
- Lowered workspace MSRV (`rust-version`) from `1.93` to `1.89` (the exact release stabilizing AVX-512F intrinsics) for broad downstream ecosystem compatibility.

## [0.1.0] - 2026-12-14

### Added
- `rgsafemath-core` (`no_std + alloc` compatible, zero mandatory dependencies):
  - Runtime-dispatched AVX-512F, AVX2+FMA, AArch64 NEON, and 4-way unrolled scalar `sum2` and `dot2`.
  - Scalar EFTs (`two_sum`, `fast_two_sum`, `two_prod`, `two_prod_fma`), Boldo-Melquiond round-to-odd `exact_fma_ro`, streaming `Sum2` (with `.merge()`), `Neumaier`, arbitrary-order `sum_k`/`dot_k`, `gemv_dot2`, `gemm_dot2`, `csr_dot2_residual`, and `verify_no_fp_contraction()`.
  - SOTA Ozaki Scheme II CRT `ozaki2_gemm` & `ozaki2_dot` with flat transposed panels, 4x4 register-tiled `u128` accumulation, power-of-two scaling, certified entrywise bounds, plus exact integer/SIMD Gram kernels (`gram_upper_u64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`).
  - Sollya-certified 32-panel degree-8 `ln_reduced`/`ln_certified`, Sterbenz-exact `ln1p_certified`, `half_minus_atan_over_pi`, and `one_minus_sum`.
  - Directed-rounding `Interval`, `ErrorClass`, and zero-dependency exact dyadic-rational oracle (`exact_sum_f64`, `exact_dot_f64`).
- `rgsafemath-capi` (`cdylib` + `staticlib`), C11 header (`include/rgsafemath.h`), C++20 wrapper (`include/rgsafemath.hpp` with FP-contraction guards), Fortran 2008 `iso_c_binding` module (`fortran/`), and PyO3 + NumPy Python bindings (`rgsafemath`).
- CMake, Meson, FPM, and Pixi build definitions plus Org-mode/Sphinx/Shibuya/Doxygen/FORD documentation.

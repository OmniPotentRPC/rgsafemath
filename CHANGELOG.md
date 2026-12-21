# Changelog

All notable changes to `rgsafemath` will be documented in this file.

## [Unreleased]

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

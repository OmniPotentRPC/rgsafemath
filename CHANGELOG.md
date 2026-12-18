# Changelog

All notable changes to `rgsafemath` will be documented in this file.

## [0.7.0] - 2026-12-18

### Added
- **Native exact GEMM, centered CRT, and commutative MPI output-lattice reduction:**
  - `gemm_exact_residual` returns the nearest-even binary64 value of exact `C - A B`, using a deferred-carry dense engine (`DeferredDense`) or a support-aware sparse panel (`SparseOuter`). `Auto` picks the cheaper of the two.
  - Selectable same-bit `exact_gemm` backends `Auto`, `BoundedLimbs`, `OutputLatticeCrt`, `OutputLatticeCrtSparseLowByte`, and `SparsePanel` share one nearest-even binary64 product (C codes 0 through 4).
  - `centered_crt_gemm_i64` returns the exact integer product. Its six center modes (`Zero`, `Fp32`, `Fp64`, `Mean`, `MeanFp32`, `MeanFp64`) change the proved radius, and they leave the integer unchanged.
  - `rgsafemath_mpi_reduce_output_lattice_residues` is a commutative modular add of packed uint8 residues. The root rounds once, after that reduction.
  - `benchmarks/results/exact_gemm_9950x.json` is the Ryzen 9 9950X receipt (`bit_exact: true` on every engine). `dense96x768x96`: `bounded_limbs` 7.86 ms, `gemm_exact_residual` 8.21 ms, `sparse_panel` 10.75 ms, `output_lattice_crt` 13.27 ms, `auto` 14.37 ms. `half_dense96x768x96`: `sparse_panel` 3.83 ms, `output_lattice_crt` 10.62 ms, `auto` 12.03 ms, `gemm_exact_residual` 19.56 ms, `bounded_limbs` 20.79 ms. `sparse_lu_panel96`: `sparse_panel` 0.190 ms, `gemm_exact_residual` 0.210 ms, `auto` 0.215 ms, `bounded_limbs` 0.687 ms, `output_lattice_crt` 5.57 ms.
- **Opt-in `OrderedF64` logical order and `RGO1` wire format:**
  - Logical indices fix the balanced-tree pairing. The little-endian `RGO1` buffer is the Rust, C11, C++20, and Python partial state. Each node rounds once, nearest even.
- **Goal-certified coarse Ozaki-II Cholesky preconditioner and RTX 5070 GPRidge:**
  - `goal_cert_gp_posterior` encloses a GP posterior mean and variance by a sharp Loewner interval when `K` is bounded below by a positive diagonal floor. A coarse Ozaki-II Cholesky factor is one allowed preconditioner. The residual is `gemm_exact_residual`. Grams use `repro_dot`.
  - `goal_cert_pcg_refine` runs PCG only on columns that still miss `(tau_mu, tau_var)` and stops by the same rule. A non-positive coarse pivot returns before PCG.
  - `benchmarks/results/gpridge_e2e_rtx5070.json` is the DD-verified RTX 5070 (`sm_120`, CUDA 13.4) end-to-end comparison against cuSOLVER FP64 and RIKEN GEMMul8 at `N = 1040`, `2048`, and `4096` (14 right-hand sides). All 36 converged runs have `mean_err_within_half: true`. The three `goal_cert_s8` rows return a nonzero `info` (573, 722, and 581) and a null NLML. At `N = 4096`, Q16.112 `s = 14` is 37.213 ms end to end, cuSOLVER FP64 is 71.104 ms, GEMMul8 `s = 14` fast is 40.768 ms, and goal-certified CRT PCG is 46.673 ms.
- **Row-batched JAX XLA FFI and zero-silent-host-copy PyTorch:**
  - `rgsafemath.jax_ops` is a drop-in row-batched XLA FFI (`axis`, `keepdims`, `jit`, nested `vmap`, `grad`). `mode="repro"` and `mode="accurate"` require strict `float64` on CPU and CUDA. CUDA handlers in `integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu` stay on the XLA platform stream.
  - PyTorch raises `DeviceContractError` for a device with no native kernel. `register_cuda_ops` loads the CUDA kernels in `integrations/gpu_ozaki/rgsafemath_cuda_ops.cu`. CPU tensors use DLPack.
- **Offline correctness-gated Kernel Tuner autotuning (`integrations/autotune/`):**
  - A tile is timed only after its oracle passes, and a deliberately lossy kernel is rejected. `emit_profiles.py` writes compile-time `tuned_profiles`.
  - `benchmarks/results/autotune_cpu_9950x.json` is the Ryzen 9 9950X AVX-512F sweep (`avx512f` true, lossy control rejected). On the largest measured length, `sum2` is 6.18x and `dot2` is 2.29x versus the untuned tile. The verified CPU `ozaki2_crt` tile (`m = n = 96`, `k = 256`, `s = 14`) is 1.38x. `ZEN5_AVX512_PROFILE` stores that measurement (`sum2` unroll 32 / prefetch 256, `dot2` unroll 32 / prefetch 128, Ozaki `MR = 6`, `NR = 16`, `KC = 256`).
  - `benchmarks/results/autotune_gpu_rtx5070.json` is the RTX 5070 (`sm_120`) Kernel Tuner sweep (lossy negative control rejected). The Ozaki-II CRT GPU kernel (`s = 14`, `128x128x256`) has 81 verified profiles. The winning tile is `(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)` at `0.724 ms`. The GPU `ReproAcc` 67-limb reduction (`N = 65536`) has 24 verified profiles. The winning config is `(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)` at `0.0487 ms`, bit-exact with CPU `repro_sum`. `RTX5070_SM120_PROFILE` in `tuned_profiles.rs` stores both winning configs.

### Changed
- **Full-exponent `repro_dot` fallback and single-pass mixed-exponent `ReproAcc`:**
  - Ordinary finite products stay on `two_prod` plus `ReproAcc`. Products that underflow or overflow the binary64 product, including cancelling overflow, use a lazy exact base-`2^-2148` accumulator, then one nearest-even rounding. Any NaN is the canonical quiet NaN `0x7ff8000000000000`.
  - With `std`, `ReproAcc::add_slice` runs an adaptive AVX-512F 2-limb signed-mantissa fast path for same-limb streams and automatically hands mixed-exponent streams (`>= 2048` remaining elements after 4 mixed vectors) to the 4096-bucket `xsum_large`-parity pass. On Ryzen 9 9950X (`benchmarks/results/xsum_parity_9950x.json`, `N = 1000000`, one thread, best of 15, Snakemake Slurm job 49952) it is bit-exact with Radford Neal's `xsum_large` at 0.112-0.492 ms versus 0.436-0.906 ms (`8.07x` faster on `uniform_0_1`, `5.36x` faster on `narrow_signed`, and `1.01x` faster on wide mixed/adversarial streams) and `3.05x-10.81x` faster than `xsum_small`.
- **Reproducible Snakemake + Slurm HPC verification workflow (`workflow/Snakefile`, `profiles/{terra,snellius,elja}/config.yaml`):**
  - Added a Snakemake + `snakemake-executor-plugin-slurm` workflow and Pixi `hpc` environment covering workspace lint/tests, Meson/C/C++ ASan+UBSan ABI verification, paired ABBA `repro_sum` regression gates against `v0.6.0` (`1.51x-3.70x` speedup across all 12 cases), and `xsum` parity benchmarks.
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
- **Bit-exact, rank-invariant `ReproAcc` (`repro`, 100% `no_std`, `#[repr(C)]`, 560 bytes, zero heap):**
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

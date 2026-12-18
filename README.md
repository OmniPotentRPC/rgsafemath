<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OmniPotentRPC/rgsafemath/main/branding/logo/rgsafemath-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/OmniPotentRPC/rgsafemath/main/branding/logo/rgsafemath-logo-light.svg" />
    <img alt="rgsafemath -- Certified Numerical Kernels" src="https://raw.githubusercontent.com/OmniPotentRPC/rgsafemath/main/branding/logo/rgsafemath-logo-light.svg" height="84" />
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

**Certified IEEE-754 numerical kernels, zero-FP64-loop `Q16.112` Ozaki Scheme II CRT GEMM/Cholesky across 8 CPU/GPU architectures, Kahan/SIAM safety primitives, and Sollya/AAA minimax special functions -- from one zero-dependency Rust core to C11, C++20, Fortran 2008, Python, CUDA, and HIP.**

- **Homepage & Documentation:** <https://rgsafemath.rgoswami.me>
- **Ozaki-II, Emulation & Hardware Instruction Matrix:** <https://rgsafemath.rgoswami.me/explanation/ozaki_and_hardware.html>
- **Public Antics Dashboard:** <https://antics.turtletech.us/share/5cfd7f90-5d0f-4d97-a4f4-2c9640dfd9f2>
- **Repository:** <https://github.com/OmniPotentRPC/rgsafemath>
- **License:** MIT

## Highlights

- **Multi-vendor zero-FP64-loop `Q16.112` Ozaki Scheme II CRT & GPU Cholesky (`v0.5.1`):** Replaces floating-point CRT loops with exact 128-bit `Q16.112` 39-bit Barrett integer reconstruction (`0` FP64, `0` `%`/`/` inside the `r`-loop), overflow/underflow-free Cauchy-Schwarz `L2` scaling (`+8.59` bits, `16.6x` error reduction at `s=12`), and Kahan NaN/interval/hybrid-split guards. Verified **0-bit identical** (exact 64-bit FNV-1a hashes across all 17 GEMM/DD configs) across **8 architectures & 3 silicon vendors**: NVIDIA H100 (`50.3-67.3 TF/s`), L40S (`22.0-27.7x`), A100 (`1.09-1.44x`), RTX 5070 (`30.6-41.3x`), TITAN RTX (`15.7-20.7x`), AMD Instinct MI210 (`MFMA`/HIP, `1.64x` DD), Intel Xeon Emerald Rapids **AMX** (`_tile_dpbssd`, `1.59-1.73x`), and AMD Ryzen 9 9950X **Zen 5 VNNI** (`vpdpbusd`, `1.41x`). GPU-resident blocked Cholesky for `gpridge` `1/r` GP covariance reaches **3.17-3.53x** over cuSOLVER FP64 on RTX 5070 (`N=8192`) with 0-bit parity between Blackwell and Ampere.
- **Kahan & SIAM numerical safety primitives (`siam.rs`, `v0.5.1`):** 256-bit MPFR-verified `no_std` implementations of `solve_quadratic_real`, `kahan_triangle_area`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `welford_stats`/`chan_merge`, `comp_horner`, `comp_clenshaw` (with forward error bound), `log1mexp`, `blue_norm2`, `ruiz_equilibrate`, `robust_complex_div`, `safe_givens`, and `mgs2_reorthogonalize`.

- **Runtime-dispatched SIMD Error-Free Transformations (EFT):** AVX-512F (8-wide dual-accumulator), AVX2+FMA (4-wide), AArch64 NEON, and 4-way unrolled scalar fallbacks for `sum2`, `dot2`, `gemv_dot2`, `gemm_dot2`, `csr_dot2_residual`, and arbitrary-order `sum_k` / `dot_k` (Ogita-Rump-Oishi).
- **Bitwise-exact software FMA & FP-contraction CI guard:** Boldo-Melquiond round-to-odd `exact_fma_ro` plus `verify_no_fp_contraction()` so `-O3 -ffp-contract=fast` / `-ffast-math` can never silently corrupt downstream builds.
- **SOTA Ozaki Scheme II CRT GEMM & Gram kernels:** Flat contiguous transposed panels, 4x4 register-tiled `u64 * u64 -> u128` modular accumulation with zero inner-loop divisions, exact power-of-two scaling, compile-time 31-bit primes, certified entrywise outward-rounded error bounds (`OzakiMode::Certified`), and exact integer/SIMD Gram matrices (`gram_upper_u64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`).
- **Sollya-certified `no_std` elementary, AAA/Mobius rational, & special kernels:**
  - Elementary (`elem`): `ln_reduced` / `ln_certified` (`< 1.21 ULP`), `ln1p_certified` (`< 1.26 ULP`), `exp_certified` (`< 0.501 ULP` incl. subnormals), `expm1_certified` (`< 0.511 ULP`), `atan_certified` (`< 0.500 ULP`), `half_minus_atan_over_pi` (`< 0.500 ULP` up to `3.9e300`), `one_minus_sum`.
  - Special (`special`, v0.2.0--v0.5.1): single-branch pole-free Mobius `(11, 11)` `erfcx_certified` (`0.507 ULP`), subnormal-exact `erfc_certified` (`0.618 ULP` to `x = 27.25`) & `erf_certified` (`0.742 ULP`), Puiseux-EFT `lambert_w0_certified` (`0.509 ULP`) & `lambert_wm1_certified` (`0.941 ULP`), Kassam-Trefethen `phi1_certified` (`0.516 ULP`, `2.37 ns/call`) & `phi2_certified` (`0.512 ULP`, `2.62 ns/call`), IEEE 754-2019 `sinpi_certified`, `cospi_certified`, and fused `sincospi_certified` (`0.605 ULP`, `~5.0 ns/call`), Sollya 8.0 `sinhc_pair_certified` (`sinh(x)/x` and `(x*cosh(x)-sinh(x))/x^3`), and Blanchard-Higham-Higham `log_add_exp_certified` (`0.500 ULP`) & `log_sum_exp_certified`.
- **Verification primitives:** Directed-rounding `Interval`, `ErrorClass` error-budget algebra, and a zero-dependency infinite-precision dyadic-rational oracle (`exact_sum_f64`, `exact_dot_f64`) for property-based and MPFR-free ground-truth audits. Finite `Interval` `+`, `-`, `*`, `div_scalar`, and `square` each move an endpoint by at most 1 ULP, outward, on AVX-512F embedded rounding, on the portable residual path, and on `no_std`.
- **Rank-invariant reductions (`repro`, v0.3.0):** 552-byte `no_std`, `#[repr(C)]`, zero-heap signed radix-$2^{32}$ superaccumulator (`ReproAcc`) with associative `.merge()` for bit-exact OpenMP, Rayon, and MPI (`MPI_Op`) reductions independent of rank count, tree topology, or input permutation. `repro_sum` is that finite-summation contract. `repro_dot` is not; see below.
- **Half-precision (`f16` / `bf16`) & Zero-copy DLPack (`v0.3.0`):** Zero-dependency `no_std` IEEE 754 `binary16` & `bfloat16` overflow-free reductions and certified mixed-precision GEMM, plus zero-copy `DLTensor` / Python `__dlpack__` interoperability for NumPy, PyTorch, and JAX tensors.
- **Zero-heap Eigen3 custom scalars (`include/rgsafemath_eigen.hpp`, v0.3.0):** 16-byte trivially-copyable `rgsafemath::dd64` (106-bit) and `rgsafemath::Interval` with full `Eigen::NumTraits` and zero-copy Eigen matrix/vector adapters (`16-58x` faster than GNU MPFR 106-bit).
- **HPC, Compiler/AD, RPC & ML Graph Drop-In Integrations (`v0.3.0`):**
  - **MPI & PMPI (`include/rgsafemath_mpi.h`, `src_mpi/rgsafemath_pmpi.c`):** Reusable `MPI_Datatype`/`MPI_Op` reproducible collectives plus a zero-code-change `LD_PRELOAD=librgsafemath_pmpi.so` interposition library making legacy `MPI_Allreduce`/`MPI_Reduce(..., MPI_DOUBLE, MPI_SUM, ...)` bit-exact across all rank counts.
  - **Direct UCX UCP (`include/rgsafemath_ucx.h`):** Recursive-doubling tag-matched (`ucp_tag_send_nbx`) and inline Active-Message (`ucp_am_send_nbx`) reproducible collectives directly over UCX UCP.
  - **Cap'n Proto (`schemas/rgsafemath.capnp`):** Zero-copy 576-byte `ReproAccFrame`, `CertifiedMatrix`, `ErrorCertificate`, and `SafeMathService` RPC schema for bit-exact federated reductions across heterogeneous services.
  - **MLIR & Enzyme AD (`integrations/mlir/`, `include/rgsafemath_enzyme.h`):** Verified MLIR (`scf`/`math`/`memref` -> LLVM IR) lowering and Enzyme (`ClangEnzyme`) forward/reverse-mode custom derivative rules with EFT/asymptotic cancellation-free gradients (`< 1 ULP` to `x = 1e150`).
  - **PyTorch & JAX (`rgsafemath.torch_ops`, `rgsafemath.jax_ops`, `integrations/jax_ffi/`):** First-class `torch.library` custom ops (`torch.compile(fullgraph=True)` + `autograd` + DLPack) and native zero-Python-overhead JAX XLA FFI (`jax.ffi` + `jax.jit`/`grad`/`vmap`). `mode="repro"` and `mode="accurate"` require strict `float64`. A device array is not copied to the host: PyTorch raises `DeviceContractError` when that device has no native kernel, and the CUDA XLA unit stays on the platform stream. The published `sum2` versus `jnp.sum` timing is the v0.4.0 CPU measurement, not a device-contract result.
- **Portable multi-ISA SIMD via Google Highway (`include/rgsafemath_highway.h`, v0.4.0):** Single target-agnostic C++17 implementation (`HWY_DYNAMIC_DISPATCH`, `-ffp-contract=off`) automatically targeting SSE4, AVX2, AVX-512, AVX3_ZEN4, NEON, SVE/SVE2, RVV, WASM SIMD128, and scalar (`0 ULP` vs certified Rust kernels on `erfcx`, `phi1`, `sum2`, `dot2`, `log_sum_exp`; `0.26 ns/call` `phi1`, `0.84 ns/call` `exp`, `11.6 ns/call` `erfcx` on Ryzen 9 9950X `AVX3_ZEN4`).
- **SIMD-accelerated `ReproAcc` & 6-prime `ozaki2_gemm` (v0.4.0):** AVX-512F/AVX2 branchless `ReproAcc` hits **2.00 Gelem/s** (`32.70 us` at `N = 65,536` -- faster than uncompensated 53-bit scalar summation while 100% bit-exact across ranks/permutations), and 6x21-bit AVX-512F `vpmuludq` `ozaki2_gemm` hits **1.65 ms** at `n = 128` (**131x faster than GNU MPFR-106** with zero error).
- **Batched AVX-512F / AVX2+FMA special & elementary slices (v0.4.0):** `exp_certified_slice` (`1.30 ns/call`, 10.6x speedup), `erfcx_certified_slice` (`11.45 ns/call`, ~22,000x faster than MPFR-106), `phi1`/`phi2` (`0.42 ns/call`), `sinpi`/`cospi` (`1.32-1.39 ns/call`), and `log_sum_exp_certified` (`3.14 ns/elem`), exposed across Rust, C11 ABI, and JAX XLA FFI.
- **Full polyglot parity:** Rust, C11, C++20 (`std::span`), Fortran 2008, and Python expose the same kernel families: batched SIMD slices, Kahan/SIAM `siam.rs`, GIL-releasing array kernels, and PEP 561 `py.typed` stubs. Packaging remains `rgsafemath-core`, the C11 ABI (`include/rgsafemath.h`), the C++20 wrapper (`include/rgsafemath.hpp`), Fortran 2008 (`fortran/`), PyO3 wheels, CMake (`-DRGSAFEMATH_WITH_HIGHWAY=ON`), Meson (`-Dwith_highway=auto`), and Pixi.

## Exact products, intervals, and goal certificates

These contracts are separate from reproducible finite summation. The **2.00 Gelem/s** figure above is the v0.4.0 AVX-512 `repro_sum` measurement at `N = 65536`. The mixed-exponent comparison is `benchmarks/results/xsum_parity_9950x.json`.

- **`repro_sum` versus `repro_dot`.** `repro_sum` rounds the exact sum of its finite inputs once, to nearest even, and is invariant under permutation and MPI partition. Any NaN becomes the canonical quiet NaN `0x7ff8000000000000`. `repro_dot` is an exact dot, not that sum. Ordinary finite products stay on `two_prod` plus `ReproAcc`. Products that underflow or overflow the binary64 product, including `2^-1022 * 2^-53` and cancelling overflow such as `f64::MAX * 2 - f64::MAX * 2 + f64::MAX`, go to a lazy exact base-`2^-2148` accumulator, then the same single nearest-even rounding and the same canonical NaN. On AVX-512F hosts, `ReproAcc::add_slice` runs an adaptive 2-limb signed-mantissa vector loop for same-limb streams and automatically hands off mixed-exponent streams (`>= 2048` remaining elements) to a 4096-bucket exponent-indexed pass (`std`). On 2026-12-18, `benchmarks/results/xsum_parity_9950x.json` (Ryzen 9 9950X, `N = 1000000`, one thread, best of 15, Snakemake Slurm job 49952) is bit-identical to `xsum_large` on all five streams at 0.112 ms to 0.492 ms versus 0.436 ms to 0.906 ms (`8.07x` faster on `uniform_0_1`, `5.36x` faster on `narrow_signed`, and `1.01x` faster on wide mixed/adversarial streams).
- **`gemm_exact_residual` and same-bit `exact_gemm`.** `gemm_exact_residual` is the nearest-even value of exact `C - A B`. `DeferredDense` always uses deferred radix-`2^64` carries. `SparseOuter` is the support-aware sparse panel. `Auto` picks the cheaper of the two. `exact_gemm` rounds the exact product once, to nearest even. These five selectors agree on those bits: `auto`, direct deferred-carry `bounded_limbs`, `sparse_panel`, `output_lattice_crt`, and `output_lattice_sparse_low_byte` (C codes 0 through 4; C++ `ExactGemmBackend`). `centered_crt_gemm_i64` is not one of those codes. It returns the exact integer product. Its six center modes (`zero`, `fp32`, `fp64`, `mean`, `mean_fp32`, `mean_fp64`) change the proved radius, not the integer. `rgsafemath_mpi_reduce_output_lattice_residues` is a commutative modular add of packed uint8 residues. The root rounds only after that reduction. `benchmarks/results/exact_gemm_9950x.json` is the Ryzen 9 9950X receipt (`bit_exact: true` on every engine). `dense96x768x96`: `bounded_limbs` 7.86 ms, `gemm_exact_residual` 8.21 ms, `sparse_panel` 10.75 ms, `output_lattice_crt` 13.27 ms, `auto` 14.37 ms. `half_dense96x768x96`: `sparse_panel` 3.83 ms, `output_lattice_crt` 10.62 ms, `auto` 12.03 ms, `gemm_exact_residual` 19.56 ms, `bounded_limbs` 20.79 ms. `sparse_lu_panel96`: `sparse_panel` 0.190 ms, `gemm_exact_residual` 0.210 ms, `auto` 0.215 ms, `bounded_limbs` 0.687 ms, `output_lattice_crt` 5.57 ms.
- **`Interval`.** Finite `+`, `-`, `*`, `div_scalar`, and dependency-aware `square` are tight to 1 ULP, outward. A build that compiles with AVX-512F and without the `portable` feature uses embedded rounding (`_mm_*_round_sd`) and does not change the process rounding mode. Every other build, including `no_std`, uses the portable residual (hardware FMA when FMA is a compile target, otherwise a scaled Dekker product, with integer significands on the subnormal and overflow fringe).
- **Opt-in `OrderedF64`.** Use this only when the balanced-tree pairing order is part of the result. Logical indices, not arrival order, fix the pairing. The little-endian `RGO1` buffer is the C, C++20, and Python partial state. Each node rounds once, nearest even. That is not `repro_sum`, which rounds one exact sum.
- **Goal certificates.** `goal_cert_gp_posterior` encloses a GP posterior mean and variance by a sharp Loewner interval when `K` is bounded below by a positive diagonal floor. The coarse factor may be an Ozaki-II Cholesky factor; it does not have to be a factor of `K`. The residual is `gemm_exact_residual`. Grams use `repro_dot`. `goal_cert_pcg_refine` runs PCG only on columns that still miss `(tau_mu, tau_var)`. A non-positive coarse pivot does not run PCG. `benchmarks/results/interval_tight_9950x.json` records 82064 passing exact rational oracle cases on a Ryzen 9 9950X across 5 builds (AVX-512F embedded rounding, portable and `no_std` Dekker residuals, and portable and `no_std` FMA intrinsics). `benchmarks/results/gpridge_e2e_rtx5070.json` is the DD-verified RTX 5070 end-to-end receipt (`sm_120`, CUDA 13.4) at `N = 1040`, `2048`, and `4096`, against cuSOLVER FP64 and RIKEN GEMMul8. It is a separate receipt from the older `N = 8192` factor-only 3.17x--3.53x figure. Of 39 method rows, the three `goal_cert_s8` rows return a nonzero `info` and a null NLML. The other 36 converged runs, including goal-certified FP64 and CRT PCG, all have `mean_err_within_half: true`.
- **JAX and PyTorch.** `rgsafemath.jax_ops` is a row-batched XLA FFI (`axis`, `keepdims`, `jit`, nested `vmap`, `grad`). `mode="repro"` and `mode="accurate"` require `float64` and a registered backend for that array's platform. CPU row kernels are `integrations/jax_ffi/rgsafemath_jax_ffi.cpp`, compiled against `jax.ffi.include_dir()` and linked to `librgsafemath`. That shared library is not a default CMake or Meson target. CUDA handlers in `integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu` keep float64 buffers on the XLA stream and do not call `cudaMemcpy`. PyTorch raises `DeviceContractError` instead of copying an unsupported device to the host. `register_cuda_ops` loads `librgsafemath_cuda_ops.so` from `integrations/gpu_ozaki/rgsafemath_cuda_ops.cu`. CPU tensors use DLPack. `pytest tests/python/` collects `test_ordered.py`, `test_gemm_exact_residual.py`, `test_goal_cert.py`, `test_jax_ops.py`, and `test_torch_device_contract.py`. The JAX and CUDA tests skip unless the FFI library path is set.
- **Kernel Tuner profiles.** `integrations/autotune/` times a tile only after its oracle passes, and it must reject a deliberately lossy kernel. `emit_profiles.py` writes `tuned_profiles`. `default_cpu_profile` follows compile-time target features, not CPUID. `benchmarks/results/autotune_cpu_9950x.json` is the Ryzen 9 9950X AVX-512F sweep (`avx512f` true, lossy control rejected). On the largest measured length, `sum2` is 6.18x and `dot2` is 2.29x versus the untuned tile; the verified CPU `ozaki2_crt` tile (`m = n = 96`, `k = 256`, `s = 14`) is 1.38x. `ZEN5_AVX512_PROFILE` is that measurement. `benchmarks/results/autotune_gpu_rtx5070.json` is the RTX 5070 (`sm_120`) Kernel Tuner sweep (lossy negative control rejected). The Ozaki-II CRT GPU kernel (`s = 14`, `128x128x256`) has 81 verified profiles; the winning tile is `(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)` at `0.724 ms`. The GPU `ReproAcc` 67-limb reduction (`N = 65536`) has 24 verified profiles; the winning config is `(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)` at `0.0487 ms`, bit-exact with CPU `repro_sum`. `RTX5070_SM120_PROFILE` in `tuned_profiles.rs` stores both winning configs. `X86_AVX2_PROFILE` stays a conservative AVX2 tile.

## Installation

### Rust

```bash
cargo add rgsafemath-core
```

### Python

```bash
pip install rgsafemath
```

### CMake, Meson, and Fortran

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
# or
meson setup build --buildtype=release && meson compile -C build
```

Fortran consumers can embed the Meson subproject with `-Dwith_par=false` and depend on `rgsafemath_dep` and `rgsafemath_f90_dep`.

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

`rgsafemath` serves as the shared certified numerical kernel layer across:

- [amsel](https://github.com/lode-org/amsel) -- Certified sparse/dense numerical solvers & Ozaki-II verification
- [GaussJacobiQuad](https://gjq.rgoswami.me) -- Modern Fortran/C/Python/Rust Gauss-Jacobi quadrature with certified SIMD/EFT kernels
- [GPRidge](https://gpridge.rgoswami.me) -- Gaussian-process surrogate acceleration with GPU-resident Q16.112 blocked Cholesky
- [rsx-rs](https://rsx.rgoswami.me) -- Exact integer Gram & statistical genetics kernels
- [rgpot](https://rgpot.rgoswami.me) -- Potential-energy library and Cap'n Proto RPC server
- [rgmin](https://rgmin.rgoswami.me) -- Local first-order minimization over `eindir` objectives
- [rgsaddle](https://rgsaddle.rgoswami.me) -- Minimum-mode and nudged-elastic-band saddle searches
- [rgdesc](https://rgdesc.rgoswami.me) -- Atomistic structural descriptors (SOAP, ACE, pair)

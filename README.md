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
- **Verification primitives:** Directed-rounding `Interval`, `ErrorClass` error-budget algebra, and a zero-dependency infinite-precision dyadic-rational oracle (`exact_sum_f64`, `exact_dot_f64`) for property-based and MPFR-free ground-truth audits.
- **Rank-invariant reductions (`repro`, v0.3.0):** 560-byte `no_std`, `#[repr(C)]`, zero-heap signed radix-$2^{32}$ superaccumulator (`ReproAcc`) with associative `.merge()` for bit-exact OpenMP, Rayon, and MPI (`MPI_Op`) reductions independent of rank count, tree topology, or input permutation.
- **Half-precision (`f16` / `bf16`) & Zero-copy DLPack (`v0.3.0`):** Zero-dependency `no_std` IEEE 754 `binary16` & `bfloat16` overflow-free reductions and certified mixed-precision GEMM, plus zero-copy `DLTensor` / Python `__dlpack__` interoperability for NumPy, PyTorch, and JAX tensors.
- **Zero-heap Eigen3 custom scalars (`include/rgsafemath_eigen.hpp`, v0.3.0):** 16-byte trivially-copyable `rgsafemath::dd64` (106-bit) and `rgsafemath::Interval` with full `Eigen::NumTraits` and zero-copy Eigen matrix/vector adapters (`16-58x` faster than GNU MPFR 106-bit).
- **HPC, Compiler/AD, RPC & ML Graph Drop-In Integrations (`v0.3.0`):**
  - **MPI & PMPI (`include/rgsafemath_mpi.h`, `src_mpi/rgsafemath_pmpi.c`):** Reusable `MPI_Datatype`/`MPI_Op` reproducible collectives plus a zero-code-change `LD_PRELOAD=librgsafemath_pmpi.so` interposition library making legacy `MPI_Allreduce`/`MPI_Reduce(..., MPI_DOUBLE, MPI_SUM, ...)` bit-exact across all rank counts.
  - **Direct UCX UCP (`include/rgsafemath_ucx.h`):** Recursive-doubling tag-matched (`ucp_tag_send_nbx`) and inline Active-Message (`ucp_am_send_nbx`) reproducible collectives directly over UCX UCP.
  - **Cap'n Proto (`schemas/rgsafemath.capnp`):** Zero-copy 576-byte `ReproAccFrame`, `CertifiedMatrix`, `ErrorCertificate`, and `SafeMathService` RPC schema for bit-exact federated reductions across heterogeneous services.
  - **MLIR & Enzyme AD (`integrations/mlir/`, `include/rgsafemath_enzyme.h`):** Verified MLIR (`scf`/`math`/`memref` -> LLVM IR) lowering and Enzyme (`ClangEnzyme`) forward/reverse-mode custom derivative rules with EFT/asymptotic cancellation-free gradients (`< 1 ULP` to `x = 1e150`).
  - **PyTorch & JAX (`rgsafemath.torch_ops`, `rgsafemath.jax_ops`, `integrations/jax_ffi/`):** First-class `torch.library` custom ops (`torch.compile(fullgraph=True)` + `autograd` + DLPack) and native zero-Python-overhead JAX XLA FFI (`jax.ffi` + `jax.jit`/`grad`/`vmap`), delivering cross-framework bit-exact graph reductions (`sum2` faster than `jnp.sum` inside `jax.jit`).
- **Portable multi-ISA SIMD via Google Highway (`include/rgsafemath_highway.h`, v0.4.0):** Single target-agnostic C++17 implementation (`HWY_DYNAMIC_DISPATCH`, `-ffp-contract=off`) automatically targeting SSE4, AVX2, AVX-512, AVX3_ZEN4, NEON, SVE/SVE2, RVV, WASM SIMD128, and scalar (`0 ULP` vs certified Rust kernels on `erfcx`, `phi1`, `sum2`, `dot2`, `log_sum_exp`; `0.26 ns/call` `phi1`, `0.84 ns/call` `exp`, `11.6 ns/call` `erfcx` on Ryzen 9 9950X `AVX3_ZEN4`).
- **SIMD-accelerated `ReproAcc` & 6-prime `ozaki2_gemm` (v0.4.0):** AVX-512F/AVX2 branchless `ReproAcc` hits **2.00 Gelem/s** (`32.70 us` at `N = 65,536` -- faster than uncompensated 53-bit scalar summation while 100% bit-exact across ranks/permutations), and 6x21-bit AVX-512F `vpmuludq` `ozaki2_gemm` hits **1.65 ms** at `n = 128` (**131x faster than GNU MPFR-106** with zero error).
- **Batched AVX-512F / AVX2+FMA special & elementary slices (v0.4.0):** `exp_certified_slice` (`1.30 ns/call`, 10.6x speedup), `erfcx_certified_slice` (`11.45 ns/call`, ~22,000x faster than MPFR-106), `phi1`/`phi2` (`0.42 ns/call`), `sinpi`/`cospi` (`1.32-1.39 ns/call`), and `log_sum_exp_certified` (`3.14 ns/elem`), exposed across Rust, C11 ABI, and JAX XLA FFI.
- **Full polyglot parity:** Rust, C11, C++20 (`std::span`), Fortran 2008, and Python expose the same kernel families: batched SIMD slices, Kahan/SIAM `siam.rs`, GIL-releasing array kernels, and PEP 561 `py.typed` stubs. Packaging remains `rgsafemath-core`, the C11 ABI (`include/rgsafemath.h`), the C++20 wrapper (`include/rgsafemath.hpp`), Fortran 2008 (`fortran/`), PyO3 wheels, CMake (`-DRGSAFEMATH_WITH_HIGHWAY=ON`), Meson (`-Dwith_highway=auto`), and Pixi.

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

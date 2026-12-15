# rgsafemath

**Certified compensated floating-point, Ozaki Scheme II GEMM, and Sollya-verified elementary kernels — from one zero-dependency Rust core to C11, C++20, Fortran 2008, and Python.**

- **Homepage & Documentation:** <https://rgsafemath.rgoswami.me>
- **Repository:** <https://github.com/OmniPotentRPC/rgsafemath>
- **License:** MIT

## Highlights

- **Runtime-dispatched SIMD Error-Free Transformations (EFT):** AVX-512F (8-wide dual-accumulator), AVX2+FMA (4-wide), AArch64 NEON, and 4-way unrolled scalar fallbacks for `sum2`, `dot2`, `gemv_dot2`, `gemm_dot2`, `csr_dot2_residual`, and arbitrary-order `sum_k` / `dot_k` (Ogita–Rump–Oishi).
- **Bitwise-exact software FMA & FP-contraction CI guard:** Boldo–Melquiond round-to-odd `exact_fma_ro` plus `verify_no_fp_contraction()` so `-O3 -ffp-contract=fast` / `-ffast-math` can never silently corrupt downstream builds.
- **SOTA Ozaki Scheme II CRT GEMM & Gram kernels:** Flat contiguous transposed panels, 4×4 register-tiled `u64 * u64 -> u128` modular accumulation with zero inner-loop divisions, exact power-of-two scaling, compile-time 31-bit primes, certified entrywise outward-rounded error bounds (`OzakiMode::Certified`), and exact integer/SIMD Gram matrices (`gram_upper_u64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`).
- **Sollya-certified `no_std` elementary, AAA/Möbius rational, & special kernels:**
  - Elementary (`elem`): `ln_reduced` / `ln_certified` (`< 1.21 ULP`), `ln1p_certified` (`< 1.26 ULP`), `exp_certified` (`< 0.501 ULP` incl. subnormals), `expm1_certified` (`< 0.511 ULP`), `atan_certified` (`< 0.500 ULP`), `half_minus_atan_over_pi` (`< 0.500 ULP` up to `3.9e300`), `one_minus_sum`.
  - Special (`special`, v0.2.0): single-branch pole-free Möbius `(11, 11)` `erfcx_certified` (`0.507 ULP`), subnormal-exact `erfc_certified` (`0.618 ULP` to `x = 27.25`) & `erf_certified` (`0.742 ULP`), Puiseux-EFT `lambert_w0_certified` (`0.509 ULP`) & `lambert_wm1_certified` (`0.941 ULP`), Kassam–Trefethen `phi1_certified` (`0.516 ULP`, `2.37 ns/call`) & `phi2_certified` (`0.512 ULP`, `2.62 ns/call`), IEEE 754-2019 `sinpi_certified` & `cospi_certified` (`0.605 ULP`, `~5.0 ns/call`), and Blanchard–Higham–Higham `log_add_exp_certified` (`0.500 ULP`) & `log_sum_exp_certified`.
- **Verification primitives:** Directed-rounding `Interval`, `ErrorClass` error-budget algebra, and a zero-dependency infinite-precision dyadic-rational oracle (`exact_sum_f64`, `exact_dot_f64`) for property-based and MPFR-free ground-truth audits.
- **Rank-invariant reductions (`repro`, v0.3.0):** 560-byte `no_std`, `#[repr(C)]`, zero-heap signed radix-$2^{32}$ superaccumulator (`ReproAcc`) with associative `.merge()` for bit-exact OpenMP, Rayon, and MPI (`MPI_Op`) reductions independent of rank count, tree topology, or input permutation.
- **Half-precision (`f16` / `bf16`) & Zero-copy DLPack (`v0.3.0`):** Zero-dependency `no_std` IEEE 754 `binary16` & `bfloat16` overflow-free reductions and certified mixed-precision GEMM, plus zero-copy `DLTensor` / Python `__dlpack__` interoperability for NumPy, PyTorch, and JAX tensors.
- **Zero-heap Eigen3 custom scalars (`include/rgsafemath_eigen.hpp`, v0.3.0):** 16-byte trivially-copyable `rgsafemath::dd64` (106-bit) and `rgsafemath::Interval` with full `Eigen::NumTraits` and zero-copy Eigen matrix/vector adapters (`16–58×` faster than GNU MPFR 106-bit).
- **Polyglot first-class packaging:** `no_std + alloc` Rust crate (`rgsafemath-core`), stable C11 ABI (`include/rgsafemath.h`), header-only + ABI C++20 wrapper (`include/rgsafemath.hpp`), Fortran 2008 `iso_c_binding` module (`fortran/`), PyO3 + NumPy Python wheels (`rgsafemath`), CMake, Meson, and Pixi.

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

- [amsel](https://github.com/lode-org/amsel) — Certified sparse/dense numerical solvers & Ozaki-II verification
- [rsx-rs](https://github.com/HaoZeke/rsx-rs) — Exact integer Gram & statistical genetics kernels
- [rgpot](https://rgpot.rgoswami.me) — Potential-energy library and Cap'n Proto RPC server
- [rgmin](https://rgmin.rgoswami.me) — Local first-order minimization over `eindir` objectives
- [rgdesc](https://rgdesc.rgoswami.me) — Atomistic structural descriptors (SOAP, ACE, pair)

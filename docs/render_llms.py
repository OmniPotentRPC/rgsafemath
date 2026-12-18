#!/usr/bin/env python3
# Copyright (c) rgsafemath developers
"""Write docs/llms.txt and docs/llms-full.txt from the Cargo.toml version.

Usage:
    python3 docs/render_llms.py
    python3 docs/render_llms.py --check
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci" / "version"))
import rgsafemath_version as rel  # noqa: E402

LLMS = ROOT / "docs" / "llms.txt"
LLMS_FULL = ROOT / "docs" / "llms-full.txt"

# Each bullet is one current API group. Both outputs print every bullet.
SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Rust (`rgsafemath-core`, `no_std + alloc`)",
        [
            "Modules: `cert`, `centered_crt`, `eft`, `elem`, `exact`, `goal_cert`, `half`, `ordered`, `ozaki`, `repro`, `siam`, `special`, `tuned_profiles`; `ndarray_ext` (`gemv_dot2_nd`, `gemm_dot2_nd`, `ozaki2_gemm_nd`) with the `ndarray` feature",
            "EFT and SIMD reductions: `two_sum`, `fast_two_sum`, `two_prod`, `two_prod_fma`, `exact_fma_ro`, `unit_roundoff`, `verify_no_fp_contraction`, `Sum2`, `Neumaier`, `sum2`, `sum2_seq`, `sum_plain`, `sum_k`, `dot2`, `dot2_seq`, `dot2_dekker`, `dot_plain`, `dot_k`, `gemv_dot2`, `gemm_dot2`, `gemm_exact_residual`, `csr_dot2_residual`",
            "Rank-invariant ReproAcc, opt-in OrderedF64, and half: `ReproAcc` (552B, canonical quiet NaN `0x7ff8000000000000`). `repro_sum` is reproducible finite summation (one nearest-even rounding, permutation and rank invariant). `repro_dot` is a different contract: ordinary products use `two_prod` plus `ReproAcc`; underflow or overflow cancellation uses a lazy base-`2^-2148` accumulator, then that same single rounding and the same canonical NaN. On AVX-512F hosts, `ReproAcc::add_slice` runs an adaptive 2-limb signed-mantissa vector pass for same-limb streams and hands off mixed-exponent streams (`std`, `>= 2048` remaining elements) to a 4096-bucket `xsum_large`-parity pass. `benchmarks/results/xsum_parity_9950x.json` is the Snakemake Slurm Ryzen 9 9950X receipt: bit-identical to `xsum_large` at `N = 1000000`, 0.112 ms to 0.492 ms versus 0.436 ms to 0.906 ms. `OrderedF64` is the opt-in `RGO1` logical-order wire, not the default reduction. Half: `REPRO_LIMBS`, `f16_to_f64`, `f64_to_f16`, `bf16_to_f64`, `f64_to_bf16`, `sum_f16_certified`, `sum_bf16_certified`, `dot_f16_certified`, `dot_bf16_certified`, `repro_sum_f16`, `repro_sum_bf16`, `gemm_f16_certified`, `gemm_bf16_certified`",
            "Ozaki Scheme II, centered CRT, output-lattice exact GEMM, tuned profiles, and goal certification: `ozaki2_dot`, `ozaki2_gemm`, `ozaki2_gemm_into`, `OzakiGemm`, `OzakiMode`, `OzakiError`, `gram_upper_u64`, `gram_upper_f64`, `gram_upper_f64_simd`, `gram_upper_f32`, `gram_upper_ozaki_ii`, `u64_values_fit_f64`, `OZAKI_II_INT8_MODULI`, `residue_gemm_mod_u8` (AVX-512 VNNI when the host has it), `centered_crt_gemm_i64` (exact integer; six `CenterMode` values Zero, Fp32, Fp64, Mean, MeanFp32, MeanFp64 change the proved radius, not the integer), `centered_crt_recommended_mode`, `exact_gemm_dispatch` (same nearest-even binary64 across `Auto`, direct deferred-carry `BoundedLimb`, `SparsePanel`, `OutputLatticeCrt`, `OutputLatticeLowByte`; centered CRT is not one of these five), `gemm_exact_residual` engines `Auto`, `DeferredDense`, and `SparseOuter`, `output_lattice_pack_residues`, `output_lattice_mod_add_inplace`, `output_lattice_finalize_from_residues`, `plan_output_lattice`, `output_lattice_exact_gemm`, `goal_cert_gp_posterior` (sharp Loewner posterior from a coarse preconditioner such as Ozaki-II Cholesky; residual is `gemm_exact_residual`, grams are `repro_dot`), `goal_cert_pcg_refine` (selective PCG on columns past `(tau_mu, tau_var)`), `GoalCertGpBounds`, `default_cpu_profile`, `CpuTunedProfile`, `GpuTunedProfile` (`integrations/autotune/` is a Kernel Tuner correctness gate. `benchmarks/results/autotune_cpu_9950x.json` is the Ryzen 9 9950X AVX-512F sweep (`avx512f` true, lossy control rejected): largest-n `sum2` 6.18x, `dot2` 2.29x, and verified CPU `ozaki2_crt` 1.38x (`m = n = 96`, `k = 256`, `s = 14`). `ZEN5_AVX512_PROFILE` is that measurement. `benchmarks/results/autotune_gpu_rtx5070.json` is the RTX 5070 (`sm_120`) Kernel Tuner sweep (lossy negative control rejected): Ozaki-II CRT GPU kernel (`s = 14`, `128x128x256`) with 81 verified profiles, winning tile `(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)` at `0.724 ms`; GPU `ReproAcc` 67-limb reduction (`N = 65536`) with 24 verified profiles, winning config `(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)` at `0.0487 ms`, bit-exact with CPU `repro_sum`. `RTX5070_SM120_PROFILE` in `tuned_profiles.rs` stores both winning configs. `benchmarks/results/exact_gemm_9950x.json` is the Ryzen 9 9950X exact-GEMM receipt (`bit_exact: true` on every engine). `dense96x768x96`: `bounded_limbs` 7.86 ms, `gemm_exact_residual` 8.21 ms, `sparse_panel` 10.75 ms, `output_lattice_crt` 13.27 ms, `auto` 14.37 ms. `half_dense96x768x96`: `sparse_panel` 3.83 ms, `output_lattice_crt` 10.62 ms, `auto` 12.03 ms, `gemm_exact_residual` 19.56 ms, `bounded_limbs` 20.79 ms. `sparse_lu_panel96`: `sparse_panel` 0.190 ms, `gemm_exact_residual` 0.210 ms, `auto` 0.215 ms, `bounded_limbs` 0.687 ms, `output_lattice_crt` 5.57 ms)",
            "Kahan/SIAM (`siam`): `blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `acos_certified`, `asin_certified`, `asinc_certified`, `asinc_deriv_certified`, `atan2_certified`, `ldexp_f64`, `ruiz_equilibrate`, `solve_quadratic_real`, `kahan_triangle_area`, `WelfordState`, `welford_stats`, `chan_merge`, `comp_horner`, `comp_clenshaw`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`",
            "Elementary and special, scalar and SIMD slices: `exp_certified`, `exp_certified_slice`, `expm1_certified`, `ln_certified`, `ln1p_certified`, `ln_reduced`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`, `erfcx_certified`, `erfcx_certified_slice`, `erfc_certified`, `erf_certified`, `lambert_w0_certified`, `lambert_wm1_certified`, `phi1_certified`, `phi1_certified_slice`, `phi2_certified`, `phi2_certified_slice`, `sinpi_certified`, `sinpi_certified_slice`, `cospi_certified`, `cospi_certified_slice`, `sincospi_certified`, `sincospi_certified_slice`, `sinhc_pair_certified`, `log_add_exp_certified`, `log_sum_exp_certified`",
            "Verification: tight 1-ULP outward finite binary64 `Interval` (`+`, `-`, `*`, `div_scalar`, `square`) via AVX-512F embedded rounding when `avx512f` is a compile target and `portable` is off, otherwise the portable residual path, including `no_std`. `benchmarks/results/interval_tight_9950x.json` records 82064 passing exact rational oracle cases on a Ryzen 9 9950X across 5 builds (AVX-512F embedded rounding, portable and `no_std` Dekker residuals, and portable and `no_std` FMA intrinsics); `ErrorClass`, `gamma`, `exact_sum_f64`, `exact_dot_f64`",
        ],
    ),
    (
        "C11 ABI (`include/rgsafemath.h`)",
        [
            "Version and EFT: `rgsafemath_abi_version`, `rgsafemath_unit_roundoff`, `rgsafemath_verify_no_fp_contraction`, `rgsafemath_two_sum`, `rgsafemath_fast_two_sum`, `rgsafemath_two_prod`, `rgsafemath_two_prod_fma`, `rgsafemath_exact_fma`",
            "Sum2, exact GEMM, centered CRT, output-lattice reduction, goal certificates, and dots: `rgsafemath_sum2_init`, `rgsafemath_sum2_add`, `rgsafemath_sum2_add_prod`, `rgsafemath_sum2_merge`, `rgsafemath_sum2_value`, `rgsafemath_sum2`, `rgsafemath_sum2_seq`, `rgsafemath_sum_k`, `rgsafemath_dot2`, `rgsafemath_dot2_seq`, `rgsafemath_dot2_dekker`, `rgsafemath_dot_k`, `rgsafemath_gemv_dot2`, `rgsafemath_gemm_dot2`, `rgsafemath_gemm_exact_residual`, `rgsafemath_exact_gemm` (backends 0..4, including `RGSAFEMATH_EXACT_GEMM_SPARSE_PANEL`), `rgsafemath_centered_crt_gemm_i64` (center modes 0..5, i128 as `out_hi`/`out_lo`), `rgsafemath_output_lattice_pack_residues`, `rgsafemath_output_lattice_mod_add_inplace`, `rgsafemath_output_lattice_finalize_from_residues`, `rgsafemath_goal_cert_gp_posterior` (optional unfinished mask), `rgsafemath_goal_cert_pcg_refine`, `rgsafemath_csr_dot2_residual`",
            "Ozaki and Gram: `rgsafemath_ozaki2_dot`, `rgsafemath_ozaki2_gemm`, `rgsafemath_gram_upper_u64`, `rgsafemath_gram_upper_f64_simd`, `rgsafemath_gram_upper_ozaki_ii`",
            "Elementary, special, and SIMD slices: `rgsafemath_ln_certified`, `rgsafemath_ln1p_certified`, `rgsafemath_exp_certified`, `rgsafemath_expm1_certified`, `rgsafemath_atan_certified`, `rgsafemath_half_minus_atan_over_pi`, `rgsafemath_one_minus_sum`, `rgsafemath_erfcx_certified`, `rgsafemath_erfc_certified`, `rgsafemath_erf_certified`, `rgsafemath_lambert_w0_certified`, `rgsafemath_lambert_wm1_certified`, `rgsafemath_phi1_certified`, `rgsafemath_phi2_certified`, `rgsafemath_sinpi_certified`, `rgsafemath_cospi_certified`, `rgsafemath_sincospi`, `rgsafemath_sinhc_pair`, `rgsafemath_log_add_exp_certified`, `rgsafemath_log_sum_exp_certified`, `rgsafemath_exp_slice`, `rgsafemath_erfcx_slice`, `rgsafemath_phi1_slice`, `rgsafemath_phi2_slice`, `rgsafemath_sinpi_slice`, `rgsafemath_cospi_slice`, `rgsafemath_sincospi_slice`",
            "ReproAcc, opt-in OrderedF64 (RGO1), and half: `rgsafemath_repro_acc_init`, `rgsafemath_repro_acc_add`, `rgsafemath_repro_acc_add_slice`, `rgsafemath_repro_acc_add_prod`, `rgsafemath_repro_acc_merge`, `rgsafemath_repro_acc_finalize`, `rgsafemath_repro_sum`, `rgsafemath_repro_dot`, `rgsafemath_ordered_new`, `rgsafemath_ordered_free`, `rgsafemath_ordered_push_bits`, `rgsafemath_ordered_push_span_bits`, `rgsafemath_ordered_merge`, `rgsafemath_ordered_finish_bits`, `rgsafemath_ordered_wire_size`, `rgsafemath_ordered_write_wire`, `rgsafemath_ordered_from_wire`, `rgsafemath_f16_to_f64`, `rgsafemath_f64_to_f16`, `rgsafemath_bf16_to_f64`, `rgsafemath_f64_to_bf16`, `rgsafemath_sum_f16`, `rgsafemath_sum_bf16`, `rgsafemath_repro_sum_f16`, `rgsafemath_repro_sum_bf16`, `rgsafemath_dot_f16`, `rgsafemath_dot_bf16`, `rgsafemath_gemm_f16`, `rgsafemath_gemm_bf16`",
            "Kahan/SIAM: `rgsafemath_blue_norm2`, `rgsafemath_angle_rad`, `rgsafemath_acute_angle_rad`, `rgsafemath_subspace_angles_rad`, `rgsafemath_log1mexp`, `rgsafemath_log_sinh_positive`, `rgsafemath_asinc_certified`, `rgsafemath_asinc_deriv_certified`, `rgsafemath_fast_acc_sum`, `rgsafemath_exact_sum_sign`, `rgsafemath_fab_sum`, `rgsafemath_welford_variance_pop`, `rgsafemath_ruiz_equilibrate`, `rgsafemath_solve_quadratic_real`, `rgsafemath_kahan_triangle_area`, `rgsafemath_comp_horner`, `rgsafemath_comp_clenshaw`, `rgsafemath_robust_complex_div`, `rgsafemath_safe_givens`, `rgsafemath_mgs2_reorthogonalize`",
        ],
    ),
    (
        "C++20 (`include/rgsafemath.hpp`, `include/rgsafemath_eigen.hpp`)",
        [
            "`rgsafemath::Sum2`, `rgsafemath::ReproAcc`, and opt-in `rgsafemath::OrderedF64` (RAII handle + `RGO1` wire methods; logical order, not `repro_sum`), inline `two_prod_fma_inline`, `verify_no_fp_contraction`, `sum2`, `dot2`, `sum_k`, `dot2_dekker`, `dot_k`, `exact_fma`, `gemm_exact_residual` (deferred-carry dense or sparse panel), `exact_gemm` (five `ExactGemmBackend` values: `Auto`, direct `BoundedLimbs`, `SparsePanel`, `OutputLatticeCrt`, `OutputLatticeCrtSparseLowByte`; same nearest-even bits), `centered_crt_gemm_i64` (exact integer; six `CenterMode` values), `output_lattice_pack_residues`, `output_lattice_mod_add_inplace`, `output_lattice_finalize_from_residues`, `goal_cert_gp_posterior`, `goal_cert_pcg_refine`, certified elementary and special wrappers (including `sincospi_certified`, `sinhc_pair_certified`, and all 7 SIMD slices), `repro_sum`, `repro_dot`, half conversions, `ozaki2_dot`, `ozaki2_gemm`, and all Kahan/SIAM primitives (`blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `asinc_certified`, `asinc_deriv_certified`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_variance_pop`, `ruiz_equilibrate`, `solve_quadratic_real`, `kahan_triangle_area`, `comp_horner`, `comp_clenshaw`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`)",
            "`std::span` overloads across reductions (`sum2`, `dot2`, `ozaki2_dot`, `sum_k`, `dot2_dekker`, `dot_k`, `one_minus_sum`, `log_sum_exp_certified`, `repro_sum`, `repro_dot`), all 7 batched SIMD slices (`exp/erfcx/phi1/phi2/sinpi/cospi/sincospi_certified_slice`), and Kahan/SIAM vector/matrix kernels (`blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_variance_pop`, `comp_horner`, `comp_clenshaw`, `ruiz_equilibrate`, `mgs2_reorthogonalize`)",
            "Eigen: outward-rounded `rgsafemath::Interval` scalar, `NumTraits`, and `rgsafemath::eigen` adapters (`sum2`, `repro_sum`, `dot2`, `ozaki2_gemm`) in `include/rgsafemath_eigen.hpp`",
        ],
    ),
    (
        "Fortran 2008 (`fortran/src/rgsafemath.f90`)",
        [
            "Module `rgsafemath`: `verify_no_fp_contraction`, `sum2`, `sum_k`, `dot2`, `dot_k`, `exact_fma`, `ozaki2_dot`",
            "Elementary and special: `ln_certified`, `ln1p_certified`, `exp_certified`, `expm1_certified`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`, `erfcx_certified`, `erfc_certified`, `erf_certified`, `lambert_w0_certified`, `lambert_wm1_certified`, `phi1_certified`, `phi2_certified`, `sinpi_certified`, `cospi_certified`, `sincospi_certified`, `sinhc_pair_certified`, `log_add_exp_certified`, `log_sum_exp_certified`",
            "SIMD slices: `exp_certified_slice`, `erfcx_certified_slice`, `phi1_certified_slice`, `phi2_certified_slice`, `sinpi_certified_slice`, `cospi_certified_slice`, `sincospi_certified_slice`",
            "ReproAcc, Sum2, and Kahan/SIAM: `repro_sum`, `repro_dot`, `fast_acc_sum`, `fab_sum`, `blue_norm2`, `safe_givens`, `solve_quadratic_real`, `comp_horner`, `comp_clenshaw`, `log1mexp`, `log_sinh_positive`, `rgsafemath_sum2_t`, `rgsafemath_sum2_init`, `rgsafemath_sum2_add`, `rgsafemath_sum2_add_prod`, `rgsafemath_sum2_merge`, `rgsafemath_sum2_value`",
        ],
    ),
    (
        "Python (`rgsafemath`: SIMD slices, Kahan/SIAM, DLPack, PyTorch, JAX)",
        [
            "NumPy module `python/rgsafemath/__init__.py` (PEP 561 typed via `py.typed` and `__init__.pyi`, GIL-releasing array kernels via `Python::allow_threads`, `#[pymodule(gil_used = false)]`): `verify_no_fp_contraction`, `unit_roundoff`, `exact_fma`, `sum2`, `sum_k`, `dot2`, `dot2_dekker`, `dot_k`, `exact_sum`, `exact_dot`, `gemv_dot2`, `gemm_dot2`, `gemm_exact_residual`, `exact_gemm` (backend `auto|bounded_limbs|sparse_panel|output_lattice_crt|output_lattice_sparse_low_byte`), `centered_crt_gemm_i64` (mode `zero|fp32|fp64|mean|mean_fp32|mean_fp64`, returns Python ints plus the pass count), `goal_cert_gp_posterior` (unchanged 5-tuple), `goal_cert_unfinished_queries`, `goal_cert_pcg_refine`, `ozaki2_dot`, `ozaki2_gemm`, `gram_upper_u64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`, `csr_dot2_residual`, opt-in `OrderedF64`",
            "Certified scalars and batched SIMD slices: `ln_certified`, `ln1p_certified`, `exp_certified[_slice]`, `expm1_certified`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`, `erfcx_certified[_slice]`, `erfc_certified`, `erf_certified`, `lambert_w0_certified`, `lambert_wm1_certified`, `phi1_certified[_slice]`, `phi2_certified[_slice]`, `sinpi_certified[_slice]`, `cospi_certified[_slice]`, `sincospi_certified[_slice]`, `sinhc_pair_certified`, `log_add_exp_certified`, `log_sum_exp_certified`",
            "Kahan/SIAM primitives: `ldexp_f64`, `atan2_certified`, `asin_certified`, `acos_certified`, `blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `asinc_certified`, `asinc_deriv_certified`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_stats`, `chan_merge`, `ruiz_equilibrate`, `solve_quadratic_real`, `kahan_triangle_area`, `comp_horner`, `comp_clenshaw`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`",
            "Half precision and rank-invariant reductions: `sum_f16`, `sum_bf16`, `repro_sum_f16`, `repro_sum_bf16`, `dot_f16`, `dot_bf16`, `gemm_f16`, `gemm_bf16`, `repro_sum`, `repro_dot`",
            "DLPack zero-copy: `dlpack_sum2`, `dlpack_repro_sum`, `dlpack_dot2`, `dlpack_repro_dot` (NumPy, PyTorch, JAX, and other CPU producers). Header: `include/rgsafemath_dlpack.h`",
            "PyTorch: `python/rgsafemath/torch_ops.py` custom ops `rgsafemath::sum2`, `rgsafemath::repro_sum`, `rgsafemath::dot2`, `rgsafemath::repro_dot`, `rgsafemath::gemm_exact_residual`, `rgsafemath::erfcx`, `rgsafemath::erfcx_deriv`, `rgsafemath::lambert_w0`, `rgsafemath::log_sum_exp`, and `rgsafemath::ozaki2_matmul` with zero silent host copies (`DeviceContractError` on unsupported devices), native CUDA device kernels in `integrations/gpu_ozaki/rgsafemath_cuda_ops.cu` loaded by `register_cuda_ops`, FakeTensor meta kernels, and autograd. CPU tensors go through DLPack. A device with no registered kernel is not copied back to the host",
            "JAX: `python/rgsafemath/jax_ops.py` drop-in row-batched XLA FFI (`axis`, `keepdims`, `jit`, nested `vmap`, `grad`, explicit `mode=\"repro\"|\"accurate\"|\"native\"`). `repro` and `accurate` require strict float64 and do not downgrade when `jax_enable_x64` is false. Backed by `integrations/jax_ffi/rgsafemath_jax_ffi.cpp`, which is not a default CMake or Meson target. CUDA execution is `integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu`: device-resident float64 buffers and the XLA platform stream, with no host staging and no `cudaMemcpy` in that unit. CPU row kernels stay in the C++ FFI. Offline tiles come from `integrations/jax_ffi/tune_rows_kt.py` and the Kernel Tuner correctness gate in `integrations/autotune/`",
        ],
    ),
    (
        "Google Highway",
        [
            "`include/rgsafemath_highway.h` and `integrations/highway/rgsafemath_highway.cc`: `rgsafemath_hwy_target_name`, `rgsafemath_hwy_sum2`, `rgsafemath_hwy_dot2`, `rgsafemath_hwy_erfcx_slice`, `rgsafemath_hwy_exp_slice`, `rgsafemath_hwy_phi1_slice`, `rgsafemath_hwy_phi2_slice`, `rgsafemath_hwy_log_sum_exp`",
        ],
    ),
    (
        "Multi-vendor Q16.112 CRT (GPU, AMX, VNNI)",
        [
            "`integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu`: zero-FP64-loop Q16.112 Barrett39 CRT, Cauchy-Schwarz L2 scaling, and Kahan guards. The same bits are checked on RTX 5070, TITAN RTX, A100, L40S, H100, and MI210",
            "`integrations/gpu_ozaki/rgsafemath_ozaki2_gpu.cu` and `integrations/gpu_ozaki/rgsafemath_cpu_etp.cc`: earlier GPU kernel and the host error-free product path",
            "`integrations/gpu_ozaki/rgsafemath_amx_ozaki2.cc`: Intel Xeon AMX (`_tile_dpbssd`). `integrations/gpu_ozaki/rgsafemath_vnni_ozaki2.cc`: AMD Zen 5 AVX-512 VNNI (`_mm512_dpbusd_epi32`). Together with the GPUs that is 8 architectures and 3 vendors at 0-bit difference",
            "`integrations/gpridge/rgsafemath_gpr_cholesky_bench.cu` and `rgsafemath_gpr_training_product.cu`: GPU-resident blocked Cholesky and NLML for the `SexpatCF` 1/r Gaussian process. `benchmarks/results/gpridge_e2e_rtx5070.json` is the DD-verified RTX 5070 (`sm_120`, CUDA 13.4) end-to-end comparison against cuSOLVER FP64 and RIKEN GEMMul8 at `N = 1040`, `2048`, and `4096`: 36/36 converged runs have `mean_err_within_half: true`. The three `goal_cert_s8` rows return a nonzero `info` and a null NLML",
        ],
    ),
    (
        "HPC, ML, and AD integrations",
        [
            "MPI: `include/rgsafemath_mpi.h` (`rgsafemath_mpi_context_t`, associative `ReproAcc` and `Sum2` user ops and collectives over MPI-3, plus commutative `rgsafemath_mpi_reduce_output_lattice_residues`, which modular-adds packed uint8 output-lattice residues across ranks before the root rounds once)",
            "UCX: `include/rgsafemath_ucx.h` (`rgsafemath_ucx_allreduce_repro_tag`, `rgsafemath_ucx_reduce_repro_am`)",
            "Enzyme AD: `include/rgsafemath_enzyme.h` forward and reverse registrations for `erfcx`, Lambert W0, `phi1`, `repro_sum`, `sum2`, `log_sum_exp`, and `dot2`",
            "Cap'n Proto: `schemas/rgsafemath.capnp`. MLIR: `integrations/mlir/rgsafemath_kernels.mlir`",
            "DLPack C header: `include/rgsafemath_dlpack.h`, used by the Python `dlpack_*` entry points",
        ],
    ),
]


def _fill(text: str) -> str:
    return text.replace("__VERSION__", rel.VERSION).replace("__MAJOR_MINOR__", rel.MAJOR_MINOR)


def _section_lines() -> list[str]:
    lines: list[str] = []
    for title, bullets in SECTIONS:
        lines.append(f"## {title}")
        lines.append("")
        lines.extend(f"- {bullet}" for bullet in bullets)
        lines.append("")
    return lines


def render_llms() -> str:
    lines = [
        "# rgsafemath",
        "",
        "> Certified compensated floating-point, multi-vendor Q16.112 Ozaki Scheme II CRT GEMM and Cholesky (CUDA, HIP, Intel AMX, AMD Zen 5 VNNI), Kahan Mindless.pdf / SIAM SISC safety primitives, Sollya/AAA minimax special functions, Google Highway multi-ISA SIMD, and rank-invariant HPC/ML/AD integrations in Rust (`no_std + alloc`), C11, C++20, Fortran 2008, and Python.",
        "",
        "- Homepage: https://rgsafemath.rgoswami.me",
        "- Ozaki-II and hardware instruction matrix: https://rgsafemath.rgoswami.me/explanation/ozaki_and_hardware.html",
        "- Full API index: https://rgsafemath.rgoswami.me/llms-full.txt (`docs/llms-full.txt`)",
        "- Public Antics analytics: https://antics.turtletech.us/share/5cfd7f90-5d0f-4d97-a4f4-2c9640dfd9f2",
        "- Repository: https://github.com/OmniPotentRPC/rgsafemath",
        "- Version: __VERSION__",
        "- Rust crate: `rgsafemath-core` __MAJOR_MINOR__ (C ABI crate `rgsafemath-capi`)",
        "- Python package: `rgsafemath` (PyO3, NumPy, SIMD array kernels, DLPack, PyTorch, JAX)",
        "- Generated by `docs/render_llms.py` from `Cargo.toml`. Do not edit by hand.",
        "",
    ]
    lines.extend(_section_lines())
    return _fill("\n".join(lines).rstrip() + "\n")


def render_llms_full() -> str:
    lines = [
        "# rgsafemath -- complete machine-readable reference",
        "",
        "`rgsafemath` v__VERSION__ (MIT, OmniPotentRPC/rgsafemath, https://rgsafemath.rgoswami.me) is a zero-dependency `no_std + alloc` core with a C11 ABI, C++20 wrappers, a Fortran 2008 module, and a Python package. It provides IEEE-754 binary64, f16, and bf16 compensated arithmetic, multi-vendor Q16.112 Ozaki Scheme II CRT matrix products and blocked Cholesky (CUDA, HIP, Intel AMX, AMD Zen 5 VNNI), Kahan Mindless.pdf and SIAM SISC/SIMAX safety primitives, Sollya-certified elementary kernels, AAA/Mobius rational-minimax special functions, directed-rounding interval enclosures, and an exact dyadic-rational oracle.",
        "",
        "Cargo dependency: `rgsafemath-core = \"__MAJOR_MINOR__\"`. For `no_std + alloc`, set `default-features = false`.",
        "",
        "Generated by `docs/render_llms.py` from `Cargo.toml`. Edit that script and rerun it. Do not edit this file by hand.",
        "",
    ]
    lines.extend(_section_lines())
    lines.extend(
        [
            "## Hardware instruction buckets",
            "",
            "Full breakdown: https://rgsafemath.rgoswami.me/explanation/ozaki_and_hardware.html",
            "",
            "- Bypasses the 1:64 FP64 pipe on AI and workstation GPUs: INT8 `IMMA` / `MFMA` GEMM, Intel AMX (`_tile_dpbssd`), AMD Zen 5 AVX-512 VNNI (`_mm512_dpbusd_epi32`), AVX-512F and AVX2 `vpmuludq`, the zero-FP64-loop 128-bit Q16.112 Barrett39 CRT (`__umul64hi`, 39-bit shifts, `__clzll`), Cauchy-Schwarz L2 scaling (`uint64` plus FP32 `__fmaf_rn`), `ReproAcc` limb reductions, and GPU-resident blocked Cholesky trailing SYRK/TRSM.",
            "- Runs explicit non-contracted FP64 where the result must match across CPU and GPU at <= 1 ULP: the certified elementary and special functions (`erfcx`, `exp`, `ln`, `lambert_w`, `phi1`, `phi2`, `sinpi`, `cospi` and their SIMD slices), `sum2` / `dot2`, and the Kahan/SIAM scalar guards.",
            "- `repro_sum` is reproducible finite summation. Ordinary `repro_dot` products use one `two_prod` before `ReproAcc`. Extreme finite products use the exact base-`2^-2148` fallback and then one nearest-even rounding. That fallback is not the `repro_sum` contract. Finite `Interval` `+`, `-`, `*`, `div_scalar`, and `square` are a separate 1 ULP outward contract.",
            "",
        ]
    )
    return _fill("\n".join(lines).rstrip() + "\n")


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: render_llms.py [--check]", file=sys.stderr)
        return 2
    expected = {LLMS: render_llms(), LLMS_FULL: render_llms_full()}
    if argv == ["--check"]:
        stale = [
            path.name
            for path, text in expected.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != text
        ]
        if stale:
            print(
                "stale or missing: " + ", ".join(stale) + "; run python3 docs/render_llms.py",
                file=sys.stderr,
            )
            return 1
        print(f"docs/llms.txt and docs/llms-full.txt carry {rel.VERSION}")
        return 0
    for path, text in expected.items():
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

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
            "Modules: `cert`, `eft`, `elem`, `half`, `ozaki`, `repro`, `siam`, `special`; `ndarray_ext` (`gemv_dot2_nd`, `gemm_dot2_nd`, `ozaki2_gemm_nd`) with the `ndarray` feature",
            "EFT and SIMD reductions: `two_sum`, `fast_two_sum`, `two_prod`, `two_prod_fma`, `exact_fma_ro`, `unit_roundoff`, `verify_no_fp_contraction`, `Sum2`, `Neumaier`, `sum2`, `sum2_seq`, `sum_plain`, `sum_k`, `dot2`, `dot2_seq`, `dot2_dekker`, `dot_plain`, `dot_k`, `gemv_dot2`, `gemm_dot2`, `csr_dot2_residual`",
            "Rank-invariant ReproAcc and half: `ReproAcc`, `REPRO_LIMBS`, `repro_sum`, `repro_dot`, `f16_to_f64`, `f64_to_f16`, `bf16_to_f64`, `f64_to_bf16`, `sum_f16_certified`, `sum_bf16_certified`, `dot_f16_certified`, `dot_bf16_certified`, `repro_sum_f16`, `repro_sum_bf16`, `gemm_f16_certified`, `gemm_bf16_certified`",
            "Ozaki Scheme II: `ozaki2_dot`, `ozaki2_gemm`, `ozaki2_gemm_into`, `OzakiGemm`, `OzakiMode`, `OzakiError`, `gram_upper_u64`, `gram_upper_f64`, `gram_upper_f64_simd`, `gram_upper_f32`, `gram_upper_ozaki_ii`, `u64_values_fit_f64`, `OZAKI_II_INT8_MODULI`",
            "Kahan/SIAM (`siam`): `blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `acos_certified`, `asin_certified`, `asinc_certified`, `asinc_deriv_certified`, `atan2_certified`, `ldexp_f64`, `ruiz_equilibrate`, `solve_quadratic_real`, `kahan_triangle_area`, `WelfordState`, `welford_stats`, `chan_merge`, `comp_horner`, `comp_clenshaw`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`",
            "Elementary and special, scalar and SIMD slices: `exp_certified`, `exp_certified_slice`, `expm1_certified`, `ln_certified`, `ln1p_certified`, `ln_reduced`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`, `erfcx_certified`, `erfcx_certified_slice`, `erfc_certified`, `erf_certified`, `lambert_w0_certified`, `lambert_wm1_certified`, `phi1_certified`, `phi1_certified_slice`, `phi2_certified`, `phi2_certified_slice`, `sinpi_certified`, `sinpi_certified_slice`, `cospi_certified`, `cospi_certified_slice`, `sincospi_certified`, `sincospi_certified_slice`, `sinhc_pair_certified`, `log_add_exp_certified`, `log_sum_exp_certified`",
            "Verification: `Interval`, `ErrorClass`, `gamma`, `exact_sum_f64`, `exact_dot_f64`",
        ],
    ),
    (
        "C11 ABI (`include/rgsafemath.h`)",
        [
            "Version and EFT: `rgsafemath_abi_version`, `rgsafemath_unit_roundoff`, `rgsafemath_verify_no_fp_contraction`, `rgsafemath_two_sum`, `rgsafemath_fast_two_sum`, `rgsafemath_two_prod`, `rgsafemath_two_prod_fma`, `rgsafemath_exact_fma`",
            "Sum2 and dots: `rgsafemath_sum2_init`, `rgsafemath_sum2_add`, `rgsafemath_sum2_add_prod`, `rgsafemath_sum2_merge`, `rgsafemath_sum2_value`, `rgsafemath_sum2`, `rgsafemath_sum2_seq`, `rgsafemath_sum_k`, `rgsafemath_dot2`, `rgsafemath_dot2_seq`, `rgsafemath_dot2_dekker`, `rgsafemath_dot_k`, `rgsafemath_gemv_dot2`, `rgsafemath_gemm_dot2`, `rgsafemath_csr_dot2_residual`",
            "Ozaki and Gram: `rgsafemath_ozaki2_dot`, `rgsafemath_ozaki2_gemm`, `rgsafemath_gram_upper_u64`, `rgsafemath_gram_upper_f64_simd`, `rgsafemath_gram_upper_ozaki_ii`",
            "Elementary, special, and SIMD slices: `rgsafemath_ln_certified`, `rgsafemath_ln1p_certified`, `rgsafemath_exp_certified`, `rgsafemath_expm1_certified`, `rgsafemath_atan_certified`, `rgsafemath_half_minus_atan_over_pi`, `rgsafemath_one_minus_sum`, `rgsafemath_erfcx_certified`, `rgsafemath_erfc_certified`, `rgsafemath_erf_certified`, `rgsafemath_lambert_w0_certified`, `rgsafemath_lambert_wm1_certified`, `rgsafemath_phi1_certified`, `rgsafemath_phi2_certified`, `rgsafemath_sinpi_certified`, `rgsafemath_cospi_certified`, `rgsafemath_sincospi`, `rgsafemath_sinhc_pair`, `rgsafemath_log_add_exp_certified`, `rgsafemath_log_sum_exp_certified`, `rgsafemath_exp_slice`, `rgsafemath_erfcx_slice`, `rgsafemath_phi1_slice`, `rgsafemath_phi2_slice`, `rgsafemath_sinpi_slice`, `rgsafemath_cospi_slice`, `rgsafemath_sincospi_slice`",
            "ReproAcc and half: `rgsafemath_repro_acc_init`, `rgsafemath_repro_acc_add`, `rgsafemath_repro_acc_add_slice`, `rgsafemath_repro_acc_add_prod`, `rgsafemath_repro_acc_merge`, `rgsafemath_repro_acc_finalize`, `rgsafemath_repro_sum`, `rgsafemath_repro_dot`, `rgsafemath_f16_to_f64`, `rgsafemath_f64_to_f16`, `rgsafemath_bf16_to_f64`, `rgsafemath_f64_to_bf16`, `rgsafemath_sum_f16`, `rgsafemath_sum_bf16`, `rgsafemath_repro_sum_f16`, `rgsafemath_repro_sum_bf16`, `rgsafemath_dot_f16`, `rgsafemath_dot_bf16`, `rgsafemath_gemm_f16`, `rgsafemath_gemm_bf16`",
            "Kahan/SIAM: `rgsafemath_blue_norm2`, `rgsafemath_angle_rad`, `rgsafemath_acute_angle_rad`, `rgsafemath_subspace_angles_rad`, `rgsafemath_log1mexp`, `rgsafemath_log_sinh_positive`, `rgsafemath_asinc_certified`, `rgsafemath_asinc_deriv_certified`, `rgsafemath_fast_acc_sum`, `rgsafemath_exact_sum_sign`, `rgsafemath_fab_sum`, `rgsafemath_welford_variance_pop`, `rgsafemath_ruiz_equilibrate`, `rgsafemath_solve_quadratic_real`, `rgsafemath_kahan_triangle_area`, `rgsafemath_comp_horner`, `rgsafemath_comp_clenshaw`, `rgsafemath_robust_complex_div`, `rgsafemath_safe_givens`, `rgsafemath_mgs2_reorthogonalize`",
        ],
    ),
    (
        "C++20 (`include/rgsafemath.hpp`, `include/rgsafemath_eigen.hpp`)",
        [
            "`rgsafemath::Sum2` and `rgsafemath::ReproAcc`, inline `two_prod_fma_inline`, `verify_no_fp_contraction`, `sum2`, `dot2`, `sum_k`, `dot2_dekker`, `dot_k`, `exact_fma`, certified elementary and special wrappers (including `sincospi_certified`, `sinhc_pair_certified`, and all 7 SIMD slices), `repro_sum`, `repro_dot`, half conversions, `ozaki2_dot`, `ozaki2_gemm`, and all Kahan/SIAM primitives (`blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `asinc_certified`, `asinc_deriv_certified`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_variance_pop`, `ruiz_equilibrate`, `solve_quadratic_real`, `kahan_triangle_area`, `comp_horner`, `comp_clenshaw`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`)",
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
            "NumPy module `python/rgsafemath/__init__.py` (PEP 561 typed via `py.typed` and `__init__.pyi`, GIL-releasing array kernels via `Python::allow_threads`, `#[pymodule(gil_used = false)]`): `verify_no_fp_contraction`, `unit_roundoff`, `exact_fma`, `sum2`, `sum_k`, `dot2`, `dot2_dekker`, `dot_k`, `exact_sum`, `exact_dot`, `gemv_dot2`, `gemm_dot2`, `ozaki2_dot`, `ozaki2_gemm`, `gram_upper_u64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`, `csr_dot2_residual`",
            "Certified scalars and batched SIMD slices: `ln_certified`, `ln1p_certified`, `exp_certified[_slice]`, `expm1_certified`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`, `erfcx_certified[_slice]`, `erfc_certified`, `erf_certified`, `lambert_w0_certified`, `lambert_wm1_certified`, `phi1_certified[_slice]`, `phi2_certified[_slice]`, `sinpi_certified[_slice]`, `cospi_certified[_slice]`, `sincospi_certified[_slice]`, `sinhc_pair_certified`, `log_add_exp_certified`, `log_sum_exp_certified`",
            "Kahan/SIAM primitives: `ldexp_f64`, `atan2_certified`, `asin_certified`, `acos_certified`, `blue_norm2`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `log1mexp`, `log_sinh_positive`, `asinc_certified`, `asinc_deriv_certified`, `fast_acc_sum`, `exact_sum_sign`, `fab_sum`, `welford_stats`, `chan_merge`, `ruiz_equilibrate`, `solve_quadratic_real`, `kahan_triangle_area`, `comp_horner`, `comp_clenshaw`, `robust_complex_div`, `safe_givens`, `mgs2_reorthogonalize`",
            "Half precision and rank-invariant reductions: `sum_f16`, `sum_bf16`, `repro_sum_f16`, `repro_sum_bf16`, `dot_f16`, `dot_bf16`, `gemm_f16`, `gemm_bf16`, `repro_sum`, `repro_dot`",
            "DLPack zero-copy: `dlpack_sum2`, `dlpack_repro_sum`, `dlpack_dot2`, `dlpack_repro_dot` (NumPy, PyTorch, JAX, and other CPU producers). Header: `include/rgsafemath_dlpack.h`",
            "PyTorch: `python/rgsafemath/torch_ops.py` custom ops `rgsafemath::sum2`, `rgsafemath::repro_sum`, `rgsafemath::dot2`, `rgsafemath::erfcx` (vectorized via `erfcx_certified_slice`), `rgsafemath::erfcx_deriv`, `rgsafemath::lambert_w0`, `rgsafemath::log_sum_exp`, and `rgsafemath::ozaki2_matmul`, with FakeTensor meta kernels, autograd, and short aliases for `torch.compile`",
            "JAX: `python/rgsafemath/jax_ops.py` XLA FFI targets `rgsafemath_xla_repro_sum_f64`, `rgsafemath_xla_sum2_f64`, `rgsafemath_xla_erfcx_f64`, `rgsafemath_xla_erfcx_deriv_f64`, `rgsafemath_xla_lambert_w0_f64`, `rgsafemath_xla_log_sum_exp_f64`, `rgsafemath_xla_ozaki2_matmul_f64`, with `custom_jvp` / `custom_vjp` for `jax.jit`",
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
            "`integrations/gpridge/rgsafemath_gpr_cholesky_bench.cu` and `rgsafemath_gpr_training_product.cu`: GPU-resident blocked Cholesky and NLML for the `SexpatCF` 1/r Gaussian process",
        ],
    ),
    (
        "HPC, ML, and AD integrations",
        [
            "MPI: `include/rgsafemath_mpi.h` (`rgsafemath_mpi_context_t`, associative `ReproAcc` and `Sum2` user ops and collectives over MPI-3)",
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

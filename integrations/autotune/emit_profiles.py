#!/usr/bin/env python3
"""Turn a CPU autotune JSON document into tuned_profiles.rs.

The Rust file is a pure function of the JSON: same winners, same bytes.
GPU profiles stay at the architectural defaults until a GPU sweep is passed
with --gpu-ozaki / --gpu-repro.
"""

from __future__ import annotations

import argparse
import json
import pathlib

UNROLLS = (4, 8, 16, 32)
PREFETCHS = (0, 64, 128, 256)
MRS = (4, 6, 8)
NRS = (8, 16, 32)
KCS = (64, 128, 256)

PORTABLE = {
    "sum2_unroll_lanes": 4,
    "sum2_prefetch_dist": 0,
    "dot2_unroll_lanes": 4,
    "dot2_prefetch_dist": 0,
    "ozaki_mr": 4,
    "ozaki_nr": 8,
    "ozaki_kc": 64,
}
ARM_NEON = {
    "sum2_unroll_lanes": 4,
    "sum2_prefetch_dist": 64,
    "dot2_unroll_lanes": 4,
    "dot2_prefetch_dist": 64,
    "ozaki_mr": 4,
    "ozaki_nr": 8,
    "ozaki_kc": 64,
}
RTX5070 = {
    "block_m": 64,
    "block_n": 64,
    "k_chunk": 64,
    "crt_unroll": 2,
    "repro_block_size": 256,
    "repro_items_per_thread": 8,
    "repro_stage_strategy": 0,
}
A100 = {
    "block_m": 128,
    "block_n": 64,
    "k_chunk": 128,
    "crt_unroll": 4,
    "repro_block_size": 512,
    "repro_items_per_thread": 16,
    "repro_stage_strategy": 1,
}


def _largest(sizes: list[dict]) -> dict:
    return max(sizes, key=lambda row: int(row["n"]))


def _require(value: int, allowed: tuple[int, ...], label: str) -> int:
    if int(value) not in allowed:
        raise SystemExit(f"{label}={value} is outside {allowed}")
    return int(value)


def measured_cpu(simd: dict, ozaki: dict) -> dict:
    sum2 = _largest(simd["kernels"]["sum2"]["sizes"])["tuned"]
    dot2 = _largest(simd["kernels"]["dot2"]["sizes"])["tuned"]
    oz = ozaki["tuned"]
    return {
        "sum2_unroll_lanes": _require(sum2["UNROLL_LANES"], UNROLLS, "sum2 unroll"),
        "sum2_prefetch_dist": _require(sum2["PREFETCH_DIST"], PREFETCHS, "sum2 prefetch"),
        "dot2_unroll_lanes": _require(dot2["UNROLL_LANES"], UNROLLS, "dot2 unroll"),
        "dot2_prefetch_dist": _require(dot2["PREFETCH_DIST"], PREFETCHS, "dot2 prefetch"),
        "ozaki_mr": _require(oz["MR"], MRS, "MR"),
        "ozaki_nr": _require(oz["NR"], NRS, "NR"),
        "ozaki_kc": _require(oz["KC"], KCS, "KC"),
    }


def combine(simd: dict, ozaki: dict, gpu_ozaki: dict | None, gpu_repro: dict | None) -> dict:
    if ozaki.get("backend") not in (None, "cpu"):
        raise SystemExit("ozaki JSON must be a --backend cpu sweep")
    for label, sweep in (("simd", simd), ("ozaki", ozaki)):
        target = str(sweep["hardware"].get("kernel_target", ""))
        if target.startswith("wasm32"):
            raise SystemExit(
                f"{label} JSON is a {target} sweep; tuned_profiles.rs holds native tiles"
            )
    flags = simd["hardware"]["isa_flags"]
    isa_path = ozaki.get("isa_path")
    if isa_path is None:
        isa_path = ozaki["hardware"]["isa_path"]
    return {
        "schema": "rgsafemath.autotune.cpu.v1",
        "hardware": simd["hardware"],
        "negative_control_rejected": bool(simd["negative_control_rejected"])
        and bool(ozaki["negative_control_rejected"]),
        "simd_eft": {
            "negative_control_rejected": bool(simd["negative_control_rejected"]),
            "ulp_tolerance": simd["ulp_tolerance"],
            "prefetch_unit": simd["prefetch_unit"],
            "compiler_flags": simd["compiler_flags"],
            "kernels": simd["kernels"],
        },
        "ozaki2_crt_cpu": {
            "negative_control_rejected": bool(ozaki["negative_control_rejected"]),
            "backend": "cpu",
            "isa_path": isa_path,
            "s": ozaki["s"],
            "moduli": ozaki["moduli"],
            "m": ozaki["m"],
            "n": ozaki["n"],
            "k": ozaki["k"],
            "oracle": ozaki["oracle"],
            "compiler_flags": ozaki["compiler_flags"],
            "untuned": ozaki["untuned"],
            "tuned": ozaki["tuned"],
            "speedup_vs_untuned": ozaki["speedup_vs_untuned"],
            "profiles_verified": ozaki["profiles_verified"],
            "profiles": ozaki["profiles"],
        },
        "profile_selection": {
            "eft_size": "largest n in each kernel",
            "ozaki": "best verified CPU tile",
            "avx512f_on_sweep_host": bool(flags.get("avx512f")),
        },
        "gpu_ozaki": gpu_ozaki,
        "gpu_repro": gpu_repro,
    }


def _cpu_struct(name: str, fields: dict, comment: str) -> str:
    return (
        f"{comment}\n"
        f"pub const {name}: CpuTunedProfile = CpuTunedProfile {{\n"
        f"    sum2_unroll_lanes: {fields['sum2_unroll_lanes']},\n"
        f"    sum2_prefetch_dist: {fields['sum2_prefetch_dist']},\n"
        f"    dot2_unroll_lanes: {fields['dot2_unroll_lanes']},\n"
        f"    dot2_prefetch_dist: {fields['dot2_prefetch_dist']},\n"
        f"    ozaki_mr: {fields['ozaki_mr']},\n"
        f"    ozaki_nr: {fields['ozaki_nr']},\n"
        f"    ozaki_kc: {fields['ozaki_kc']},\n"
        f"}};\n"
    )


def _gpu_struct(name: str, fields: dict, comment: str) -> str:
    return (
        f"{comment}\n"
        f"pub const {name}: GpuTunedProfile = GpuTunedProfile {{\n"
        f"    block_m: {fields['block_m']},\n"
        f"    block_n: {fields['block_n']},\n"
        f"    k_chunk: {fields['k_chunk']},\n"
        f"    crt_unroll: {fields['crt_unroll']},\n"
        f"    repro_block_size: {fields['repro_block_size']},\n"
        f"    repro_items_per_thread: {fields['repro_items_per_thread']},\n"
        f"    repro_stage_strategy: {fields['repro_stage_strategy']},\n"
        f"}};\n"
    )


def render_rust(combined: dict) -> str:
    simd = combined["simd_eft"]
    ozaki = combined["ozaki2_crt_cpu"]
    # simd in the combined document is trimmed; the sweep document is nested
    # either as the raw tuner payload (kernels at top) or already trimmed.
    if "kernels" not in simd and "simd_eft" in combined:
        simd = combined["simd_eft"]
    measured = measured_cpu(
        {"kernels": simd["kernels"], "ulp_tolerance": simd.get("ulp_tolerance", 1)},
        ozaki,
    )
    hardware = combined["hardware"]
    flags = hardware.get("isa_flags", {})
    model = str(hardware.get("model_name", "unknown")).replace("\n", " ")
    avx512 = bool(flags.get("avx512f"))
    if avx512:
        zen5 = measured
        avx2 = PORTABLE | {
            "sum2_unroll_lanes": 8,
            "dot2_unroll_lanes": 8,
            "sum2_prefetch_dist": 64,
            "dot2_prefetch_dist": 64,
            "ozaki_mr": 6,
            "ozaki_nr": 16,
            "ozaki_kc": 128,
        }
        host_note = (
            f"// Sweep host: {model}\n"
            "// avx512f was set. ZEN5_AVX512_PROFILE is that measurement.\n"
            "// X86_AVX2_PROFILE stays a conservative AVX2 tile, not a second sweep."
        )
    else:
        zen5 = measured
        avx2 = measured
        host_note = (
            f"// Sweep host: {model}\n"
            "// That CPUID did not advertise avx512f. The winning tiles are\n"
            "// installed in both ZEN5_AVX512_PROFILE and X86_AVX2_PROFILE.\n"
            "// Replace the Zen 5 constant after a sweep on an AVX-512 host."
        )
    rtx = dict(RTX5070)
    a100 = dict(A100)
    rtx_measured = False
    a100_measured = False
    for payload, keys in (
        (combined.get("gpu_ozaki"), ("block_m", "block_n", "k_chunk", "crt_unroll")),
        (combined.get("gpu_repro"), ("repro_block_size", "repro_items_per_thread", "repro_stage_strategy")),
    ):
        if not payload or not payload.get("tuned") or not payload.get("arch"):
            continue
        arch = str(payload["arch"])
        target = rtx if "sm_120" in arch else a100 if "sm_80" in arch else None
        if target is None:
            continue
        if "sm_120" in arch:
            rtx_measured = True
        elif "sm_80" in arch:
            a100_measured = True
        tuned = payload["tuned"]
        if "block_m" in keys:
            target["block_m"] = int(tuned["BLOCK_M"])
            target["block_n"] = int(tuned["BLOCK_N"])
            target["k_chunk"] = int(tuned["K_CHUNK"])
            target["crt_unroll"] = int(tuned["CRT_UNROLL"])
        else:
            target["repro_block_size"] = int(tuned["BLOCK_SIZE"])
            target["repro_items_per_thread"] = int(tuned["ITEMS_PER_THREAD"])
            target["repro_stage_strategy"] = int(tuned["STAGE_STRATEGY"])
    rtx_comment = (
        "// Measured on NVIDIA GeForce RTX 5070 (sm_120) via Kernel Tuner."
        if rtx_measured
        else "// Architectural default for sm_120 until a GPU sweep overwrites it."
    )
    a100_comment = (
        "// Measured on NVIDIA A100 (sm_80) via Kernel Tuner."
        if a100_measured
        else "// Architectural default for sm_80 until a GPU sweep overwrites it."
    )
    lines = [
        "// MIT License",
        "// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>",
        "//",
        "// Compile-time tile sizes for Sum2/Dot2, Ozaki-II CRT GEMM, and the",
        "// GPU ReproAcc reduction. Generated by integrations/autotune/emit_profiles.py.",
        "// Prefetch distances are bytes. Do not edit the numeric tiles by hand;",
        "// rerun the tuner and the emitter.",
        "",
        "/// CPU tile selected for one microarchitecture.",
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
        "pub struct CpuTunedProfile {",
        "    /// Independent TwoSum lanes in `sum2`.",
        "    pub sum2_unroll_lanes: u32,",
        "    /// Software prefetch distance for `sum2`, in bytes. Zero disables it.",
        "    pub sum2_prefetch_dist: u32,",
        "    /// Independent TwoProd/TwoSum lanes in `dot2`.",
        "    pub dot2_unroll_lanes: u32,",
        "    /// Software prefetch distance for `dot2`, in bytes. Zero disables it.",
        "    pub dot2_prefetch_dist: u32,",
        "    /// Ozaki-II microkernel rows.",
        "    pub ozaki_mr: u32,",
        "    /// Ozaki-II microkernel columns.",
        "    pub ozaki_nr: u32,",
        "    /// Ozaki-II K panel.",
        "    pub ozaki_kc: u32,",
        "}",
        "",
        "/// GPU tile for the CRT GEMM and the 67-limb ReproAcc reduction.",
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
        "pub struct GpuTunedProfile {",
        "    pub block_m: u32,",
        "    pub block_n: u32,",
        "    pub k_chunk: u32,",
        "    pub crt_unroll: u32,",
        "    pub repro_block_size: u32,",
        "    pub repro_items_per_thread: u32,",
        "    /// 0: one shared superaccumulator per CTA. 1: warp-staged limb merge.",
        "    pub repro_stage_strategy: u32,",
        "}",
        "",
        host_note,
        _cpu_struct("ZEN5_AVX512_PROFILE", zen5, "").rstrip(),
        _cpu_struct("X86_AVX2_PROFILE", avx2, "").rstrip(),
        _cpu_struct(
            "ARM_NEON_PROFILE",
            ARM_NEON,
            "// Four NEON f64 lanes. Not from a sweep on this tree.",
        ).rstrip(),
        _cpu_struct(
            "PORTABLE_PROFILE",
            PORTABLE,
            "// Scalar 4-wide tile used when no SIMD target feature is enabled.",
        ).rstrip(),
        _gpu_struct(
            "RTX5070_SM120_PROFILE",
            rtx,
            rtx_comment,
        ).rstrip(),
        _gpu_struct(
            "A100_SM80_PROFILE",
            a100,
            a100_comment,
        ).rstrip(),
        "",
        "/// Profile for the features this translation unit was compiled with.",
        "///",
        "/// `target_feature` is a compile-time flag (`-C target-cpu`), not a",
        "/// runtime CPUID probe. A generic `x86_64` build selects",
        "/// [`PORTABLE_PROFILE`] even on a Zen 5 host.",
        "#[inline]",
        "pub const fn default_cpu_profile() -> CpuTunedProfile {",
        "    if cfg!(all(target_arch = \"x86_64\", target_feature = \"avx512f\")) {",
        "        ZEN5_AVX512_PROFILE",
        "    } else if cfg!(all(target_arch = \"x86_64\", target_feature = \"avx2\")) {",
        "        X86_AVX2_PROFILE",
        "    } else if cfg!(all(target_arch = \"aarch64\", target_feature = \"neon\")) {",
        "        ARM_NEON_PROFILE",
        "    } else {",
        "        PORTABLE_PROFILE",
        "    }",
        "}",
        "",
        "#[cfg(test)]",
        "mod tests {",
        "    use super::{",
        "        default_cpu_profile, A100_SM80_PROFILE, ARM_NEON_PROFILE, CpuTunedProfile,",
        "        GpuTunedProfile, PORTABLE_PROFILE, RTX5070_SM120_PROFILE, X86_AVX2_PROFILE,",
        "        ZEN5_AVX512_PROFILE,",
        "    };",
        "",
        "    fn legal_cpu(profile: CpuTunedProfile) {",
        "        assert!(matches!(profile.sum2_unroll_lanes, 4 | 8 | 16 | 32));",
        "        assert!(matches!(profile.dot2_unroll_lanes, 4 | 8 | 16 | 32));",
        "        assert!(matches!(profile.sum2_prefetch_dist, 0 | 64 | 128 | 256));",
        "        assert!(matches!(profile.dot2_prefetch_dist, 0 | 64 | 128 | 256));",
        "        assert!(matches!(profile.ozaki_mr, 4 | 6 | 8));",
        "        assert!(matches!(profile.ozaki_nr, 8 | 16 | 32));",
        "        assert!(matches!(profile.ozaki_kc, 64 | 128 | 256));",
        "    }",
        "",
        "    fn legal_gpu(profile: GpuTunedProfile) {",
        "        assert!(matches!(profile.block_m, 32 | 64 | 128));",
        "        assert!(matches!(profile.block_n, 32 | 64 | 128));",
        "        assert!(matches!(profile.k_chunk, 32 | 64 | 128));",
        "        assert!(matches!(profile.crt_unroll, 1 | 2 | 4));",
        "        assert!(matches!(profile.repro_block_size, 128 | 256 | 512));",
        "        assert!(matches!(profile.repro_items_per_thread, 4 | 8 | 16 | 32));",
        "        assert!(matches!(profile.repro_stage_strategy, 0 | 1));",
        "    }",
        "",
        "    #[test]",
        "    fn every_profile_is_in_the_search_space() {",
        "        legal_cpu(ZEN5_AVX512_PROFILE);",
        "        legal_cpu(X86_AVX2_PROFILE);",
        "        legal_cpu(ARM_NEON_PROFILE);",
        "        legal_cpu(PORTABLE_PROFILE);",
        "        legal_gpu(RTX5070_SM120_PROFILE);",
        "        legal_gpu(A100_SM80_PROFILE);",
        "    }",
        "",
        "    #[test]",
        "    fn default_cpu_profile_follows_target_features() {",
        "        let profile = default_cpu_profile();",
        "        if cfg!(all(target_arch = \"x86_64\", target_feature = \"avx512f\")) {",
        "            assert_eq!(profile, ZEN5_AVX512_PROFILE);",
        "        } else if cfg!(all(target_arch = \"x86_64\", target_feature = \"avx2\")) {",
        "            assert_eq!(profile, X86_AVX2_PROFILE);",
        "        } else if cfg!(all(target_arch = \"aarch64\", target_feature = \"neon\")) {",
        "            assert_eq!(profile, ARM_NEON_PROFILE);",
        "        } else {",
        "            assert_eq!(profile, PORTABLE_PROFILE);",
        "        }",
        "    }",
        "}",
        "",
    ]
    return "\n".join(lines)


def _load(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit tuned_profiles.rs from autotune JSON.")
    parser.add_argument("--simd", type=pathlib.Path, help="tune_simd_eft.py JSON")
    parser.add_argument("--ozaki", type=pathlib.Path, help="tune_ozaki2_crt.py --backend cpu JSON")
    parser.add_argument("--results", type=pathlib.Path, help="Already combined autotune JSON")
    parser.add_argument("--gpu-ozaki", type=pathlib.Path, default=None)
    parser.add_argument("--gpu-repro", type=pathlib.Path, default=None)
    parser.add_argument("--json", type=pathlib.Path, help="Where to write the combined JSON")
    parser.add_argument("--rust", type=pathlib.Path, required=True)
    cli = parser.parse_args()

    if cli.results is not None:
        combined = _load(cli.results)
        # Allow a combined file to be re-rendered. Rebuild the CPU tiles from
        # the nested sweep sections, which use the tuner schema.
        simd_raw = combined["simd_eft"]
        if "kernels" not in simd_raw:
            raise SystemExit("combined JSON is missing simd_eft.kernels")
        ozaki_raw = combined["ozaki2_crt_cpu"]
        hardware = combined["hardware"]
        simd_raw = {**simd_raw, "hardware": hardware}
        ozaki_raw = {**ozaki_raw, "hardware": hardware}
        gpu_ozaki = _load(cli.gpu_ozaki) if cli.gpu_ozaki else combined.get("gpu_ozaki")
        gpu_repro = _load(cli.gpu_repro) if cli.gpu_repro else combined.get("gpu_repro")
        combined = combine(simd_raw, ozaki_raw, gpu_ozaki, gpu_repro)
    else:
        if cli.simd is None or cli.ozaki is None:
            raise SystemExit("pass --simd and --ozaki, or --results")
        gpu_ozaki = _load(cli.gpu_ozaki) if cli.gpu_ozaki else None
        gpu_repro = _load(cli.gpu_repro) if cli.gpu_repro else None
        combined = combine(_load(cli.simd), _load(cli.ozaki), gpu_ozaki, gpu_repro)

    if not combined["negative_control_rejected"]:
        raise SystemExit("refusing to emit profiles: a negative control was not rejected")

    rust = render_rust(combined)
    cli.rust.parent.mkdir(parents=True, exist_ok=True)
    cli.rust.write_text(rust, encoding="utf-8")
    if cli.json is not None:
        cli.json.parent.mkdir(parents=True, exist_ok=True)
        cli.json.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

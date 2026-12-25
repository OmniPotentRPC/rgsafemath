#!/usr/bin/env python3
"""Correctness-gated Kernel Tuner for an s=14 Ozaki-II CRT GEMM.

CPU: C++ tiled microkernel, AVX-512 VNNI when the compiler enables it and
AVX-VNNI otherwise (`g++ -O3 -march=native`). `--wasm` compiles the scalar
tile with em++ and runs it under Node.
GPU: CUDA tile / K-chunk / CRT-unroll search for sm_120 and sm_80.
That CUDA tuner is not a WebAssembly object.
Every candidate is compared, before timing, to
a Chinese-Remainder reconstruction of the exact integer product. A kernel
that reduces with a truncated modulus and a wrong Barrett shift must be
rejected.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile

import numpy as np
from wasm_runner import EMCC_FLAGS, compile_js, emit_llvm, run_js

MODULI = (
    256,
    255,
    253,
    251,
    247,
    239,
    233,
    229,
    227,
    223,
    217,
    211,
    199,
    197,
)
S_MODULI = len(MODULI)
CPU_SHAPE = (96, 96, 256)  # M, N, K; divisible by every MR, NR, KC below
GPU_SHAPE = (128, 128, 256)
MR_CHOICES = (4, 6, 8)
NR_CHOICES = (8, 16, 32)
KC_CHOICES = (64, 128, 256)
BLOCK_M_CHOICES = (32, 64, 128)
BLOCK_N_CHOICES = (32, 64, 128)
K_CHUNK_CHOICES = (32, 64, 128)
CRT_UNROLL_CHOICES = (1, 2, 4)
UNTUNED_CPU = {"MR": 4, "NR": 8, "KC": 64}
NATIVE_FLAGS = ["-O3", "-std=c++17", "-march=native", "-ffp-contract=off"]
WASM_FLAGS = list(EMCC_FLAGS)
_USE_WASM = False
CPU_REPS = 3


def _gxx() -> str:
    found = shutil.which("g++")
    if not found:
        raise SystemExit("g++ is not on PATH")
    return found


def hardware_fingerprint() -> dict:
    model = ""
    flags = ""
    cpuinfo = pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    for line in cpuinfo.splitlines():
        if line.startswith("model name") and not model:
            model = line.split(":", 1)[1].strip()
        elif line.startswith("flags") and not flags:
            flags = line.split(":", 1)[1].strip()
    flagset = set(flags.split())
    interesting = (
        "avx2",
        "fma",
        "avx_vnni",
        "avx512f",
        "avx512vl",
        "avx512vnni",
        "avx512bw",
        "avx512dq",
        "avx512bf16",
    )
    isa_flags = {name: name in flagset for name in interesting}
    if isa_flags["avx512f"] and isa_flags["avx512vnni"]:
        isa_path = "avx512vnni"
    elif isa_flags["avx_vnni"] or (isa_flags["avx512vnni"] and isa_flags["avx512vl"]):
        isa_path = "avx-vnni"
    else:
        isa_path = "scalar"
    return {
        "hostname": socket.gethostname(),
        "model_name": model,
        "logical_cpus": os.cpu_count(),
        "isa_flags": isa_flags,
        "isa_path": isa_path,
    }


def crt_one(residues: list[int], moduli: tuple[int, ...] = MODULI) -> int:
    """Garner reconstruction. `residues[i]` is already reduced modulo `moduli[i]`."""
    value = 0
    product = 1
    for residue, modulus in zip(residues, moduli, strict=True):
        term = ((residue - value) % modulus) * pow(product % modulus, -1, modulus) % modulus
        value += term * product
        product *= modulus
    return value


def exact_integer_gemm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.uint64) @ b.astype(np.uint64)


def crt_oracle(exact: np.ndarray) -> np.ndarray:
    """Rebuild every entry from its s=14 residues. Must match `exact`."""
    out = np.empty(exact.shape, dtype=np.uint64)
    flat_in = exact.reshape(-1)
    flat_out = out.reshape(-1)
    for index, value in enumerate(flat_in.tolist()):
        residues = [int(value) % modulus for modulus in MODULI]
        flat_out[index] = crt_one(residues)
    return out


def _mul_u32(lo: int, hi: int, factor: int) -> tuple[int, int]:
    """CUDA-side 128-bit multiply by a small factor, mirrored for the host test."""
    mask = 0xFFFFFFFF
    lo0 = lo & mask
    lo1 = (lo >> 32) & mask
    hi0 = hi & mask
    hi1 = (hi >> 32) & mask
    p0 = lo0 * factor
    p1 = lo1 * factor
    p2 = hi0 * factor
    p3 = hi1 * factor
    c0 = p0 & mask
    s1 = (p0 >> 32) + (p1 & mask)
    c1 = s1 & mask
    s2 = (p1 >> 32) + (s1 >> 32) + (p2 & mask)
    c2 = s2 & mask
    s3 = (p2 >> 32) + (s2 >> 32) + (p3 & mask)
    c3 = s3 & mask
    return c0 | (c1 << 32), c2 | (c3 << 32)


def _mod_u128(lo: int, hi: int, modulus: int) -> int:
    two64 = pow(2, 64, modulus)
    return (lo % modulus + (hi % modulus) * two64) % modulus


def wide_crt_one(residues: list[int], moduli: tuple[int, ...] = MODULI) -> int:
    """Device CRT (explicit 128-bit limbs, no __int128 division) as host integers."""
    x_lo = residues[0]
    x_hi = 0
    m_lo = moduli[0]
    m_hi = 0
    for index in range(1, len(moduli)):
        modulus = moduli[index]
        current = _mod_u128(x_lo, x_hi, modulus)
        mixed = _mod_u128(m_lo, m_hi, modulus)
        inverse = pow(mixed, -1, modulus)
        diff = (residues[index] + modulus - current) % modulus
        term = (diff * inverse) % modulus
        prod_lo, prod_hi = _mul_u32(m_lo, m_hi, term)
        total = ((x_hi << 64) | x_lo) + ((prod_hi << 64) | prod_lo)
        x_lo = total & ((1 << 64) - 1)
        x_hi = total >> 64
        grown = ((m_hi << 64) | m_lo) * modulus
        m_lo = grown & ((1 << 64) - 1)
        m_hi = grown >> 64
    # The modulus product is 110 bits. Callers that know the representative
    # fits in 64 bits (every GEMM entry in this driver) can use the low limb.
    return (x_hi << 64) | x_lo


def check_wide_crt(samples: int = 64) -> None:
    rng = np.random.default_rng(20261217)
    for _ in range(samples):
        residues = [int(rng.integers(0, modulus)) for modulus in MODULI]
        if wide_crt_one(residues) != crt_one(residues):
            raise RuntimeError("wide CRT diverges from Garner")


def make_factors(m: int, n: int, k: int, seed: int = 20261217) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # 1..120 stays positive in the signed half of VNNI's byte multiply.
    a = rng.integers(1, 121, size=(m, k), dtype=np.uint8)
    b = rng.integers(1, 121, size=(k, n), dtype=np.uint8)
    return a, b


def reference_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    exact = exact_integer_gemm(a, b)
    rebuilt = crt_oracle(exact)
    if not np.array_equal(exact, rebuilt):
        raise RuntimeError("s=14 CRT oracle does not match the integer GEMM")
    return rebuilt


CPU_SOURCE = r"""
#pragma push_macro("MR")
#pragma push_macro("NR")
#pragma push_macro("KC")
#undef MR
#undef NR
#undef KC
#if !defined(__EMSCRIPTEN__)
#include <immintrin.h>
#endif
#include <cstdint>
#include <cstdlib>
#include <cstring>
#pragma pop_macro("KC")
#pragma pop_macro("NR")
#pragma pop_macro("MR")

static constexpr uint32_t kMods[14] = {
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197
};

struct Barrett {
    uint32_t p;
    uint32_t mu;
    int shift;
};

static inline Barrett make_barrett(uint32_t p) {
    Barrett b;
#ifdef LOSSY_BARRETT
    // Truncated modulus and a shift that is far too short. No repair loop:
    // a correction pass would hide the fault the negative control must hit.
    b.p = p >> 1;
    if (b.p < 2u) {
        b.p = 2u;
    }
    b.shift = 16;
    b.mu = (1u << 16) / b.p;
#else
    b.p = p;
    b.shift = 32;
    b.mu = static_cast<uint32_t>((1ull << 32) / p);
#endif
    return b;
}

static inline uint32_t barrett_reduce(Barrett b, uint32_t x) {
#ifdef LOSSY_BARRETT
    const uint64_t q = (static_cast<uint64_t>(x) * b.mu) >> b.shift;
    const uint64_t qp = q * b.p;
    uint32_t r = static_cast<uint32_t>(static_cast<uint64_t>(x) - qp);
    if (r >= b.p) {
        r -= b.p;
    }
    return r;
#else
    const uint64_t q = (static_cast<uint64_t>(x) * b.mu) >> 32;
    uint64_t r = static_cast<uint64_t>(x) - q * b.p;
    while (r >= b.p) {
        r -= b.p;
    }
    return static_cast<uint32_t>(r);
#endif
}

static inline uint32_t mod_inv(uint32_t a, uint32_t m) {
    int64_t t = 0;
    int64_t new_t = 1;
    int64_t r = m;
    int64_t new_r = static_cast<int64_t>(a % m);
    while (new_r != 0) {
        const int64_t q = r / new_r;
        const int64_t tmp_t = new_t;
        new_t = t - q * new_t;
        t = tmp_t;
        const int64_t tmp_r = new_r;
        new_r = r - q * new_r;
        r = tmp_r;
    }
    if (t < 0) {
        t += m;
    }
    return static_cast<uint32_t>(t);
}

static inline uint64_t crt14(const uint32_t residue[14]) {
    unsigned __int128 value = residue[0];
    unsigned __int128 product = kMods[0];
    for (int i = 1; i < 14; ++i) {
        const uint32_t modulus = kMods[i];
        const uint32_t current = static_cast<uint32_t>(value % modulus);
        const uint32_t mixed = static_cast<uint32_t>(product % modulus);
        const uint32_t inverse = mod_inv(mixed, modulus);
        const uint32_t diff = (residue[i] + modulus - current) % modulus;
        const uint32_t term = static_cast<uint32_t>(
            (static_cast<uint64_t>(diff) * inverse) % modulus);
        value += static_cast<unsigned __int128>(term) * product;
        product *= modulus;
    }
    return static_cast<uint64_t>(value);
}

static void pack_panel(const uint8_t *b, int ldb, uint32_t *packed) {
    for (int kk = 0; kk < KC; kk += 4) {
        uint32_t *row = packed + (kk / 4) * NR;
        for (int c = 0; c < NR; ++c) {
            uint32_t lane = 0;
            for (int t = 0; t < 4; ++t) {
                lane |= static_cast<uint32_t>(b[(kk + t) * ldb + c]) << (8 * t);
            }
            row[c] = lane;
        }
    }
}

static void micro_tile(
    const uint8_t *a, int lda, const uint32_t *packed, uint32_t *c, int ldc, Barrett bar) {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && (NR % 16 == 0)
    constexpr int kLanes = 16;
    constexpr int kVec = NR / kLanes;
    __m512i acc[MR][kVec];
    for (int r = 0; r < MR; ++r) {
        for (int v = 0; v < kVec; ++v) {
            acc[r][v] = _mm512_setzero_si512();
        }
    }
    for (int kk = 0; kk < KC; kk += 4) {
        const uint32_t *pk = packed + (kk / 4) * NR;
        for (int r = 0; r < MR; ++r) {
            const uint8_t *ar = a + r * lda + kk;
            const uint32_t ap = static_cast<uint32_t>(ar[0])
                | (static_cast<uint32_t>(ar[1]) << 8)
                | (static_cast<uint32_t>(ar[2]) << 16)
                | (static_cast<uint32_t>(ar[3]) << 24);
            const __m512i va = _mm512_set1_epi32(static_cast<int>(ap));
            for (int v = 0; v < kVec; ++v) {
                const __m512i vb = _mm512_load_si512(pk + v * kLanes);
                acc[r][v] = _mm512_dpbusd_epi32(acc[r][v], va, vb);
            }
        }
    }
    for (int r = 0; r < MR; ++r) {
        for (int v = 0; v < kVec; ++v) {
            alignas(64) uint32_t tmp[kLanes];
            _mm512_store_si512(tmp, acc[r][v]);
            for (int lane = 0; lane < kLanes; ++lane) {
                const uint32_t add = barrett_reduce(bar, tmp[lane]);
                const int col = v * kLanes + lane;
                c[r * ldc + col] = barrett_reduce(bar, c[r * ldc + col] + add);
            }
        }
    }
#elif (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
    constexpr int kLanes = 8;
    constexpr int kVec = NR / kLanes;
    __m256i acc[MR][kVec];
    for (int r = 0; r < MR; ++r) {
        for (int v = 0; v < kVec; ++v) {
            acc[r][v] = _mm256_setzero_si256();
        }
    }
    for (int kk = 0; kk < KC; kk += 4) {
        const uint32_t *pk = packed + (kk / 4) * NR;
        for (int r = 0; r < MR; ++r) {
            const uint8_t *ar = a + r * lda + kk;
            const uint32_t ap = static_cast<uint32_t>(ar[0])
                | (static_cast<uint32_t>(ar[1]) << 8)
                | (static_cast<uint32_t>(ar[2]) << 16)
                | (static_cast<uint32_t>(ar[3]) << 24);
            const __m256i va = _mm256_set1_epi32(static_cast<int>(ap));
            for (int v = 0; v < kVec; ++v) {
                const __m256i vb = _mm256_load_si256(
                    reinterpret_cast<const __m256i *>(pk + v * kLanes));
                acc[r][v] = _mm256_dpbusd_epi32(acc[r][v], va, vb);
            }
        }
    }
    for (int r = 0; r < MR; ++r) {
        for (int v = 0; v < kVec; ++v) {
            alignas(32) uint32_t tmp[kLanes];
            _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), acc[r][v]);
            for (int lane = 0; lane < kLanes; ++lane) {
                const uint32_t add = barrett_reduce(bar, tmp[lane]);
                const int col = v * kLanes + lane;
                c[r * ldc + col] = barrett_reduce(bar, c[r * ldc + col] + add);
            }
        }
    }
#else
    for (int r = 0; r < MR; ++r) {
        for (int ccol = 0; ccol < NR; ++ccol) {
            uint32_t acc = 0;
            const uint8_t *ar = a + r * lda;
            for (int kk = 0; kk < KC; kk += 4) {
                const uint32_t lane = packed[(kk / 4) * NR + ccol];
                for (int t = 0; t < 4; ++t) {
                    const uint32_t bb = (lane >> (8 * t)) & 0xffu;
                    acc += static_cast<uint32_t>(ar[kk + t]) * bb;
                }
            }
            const uint32_t add = barrett_reduce(bar, acc);
            c[r * ldc + ccol] = barrett_reduce(bar, c[r * ldc + ccol] + add);
        }
    }
#endif
}

__attribute__((noinline))
void rgsm_ozaki(
    const uint8_t *a, const uint8_t *b, uint64_t *c, int m, int n, int k,
    uint32_t *residues, uint32_t *packed) {
    const int slice = m * n;
    std::memset(residues, 0, sizeof(uint32_t) * static_cast<size_t>(14 * slice));
    for (int mod_i = 0; mod_i < 14; ++mod_i) {
        uint32_t *slice_ptr = residues + mod_i * slice;
        const Barrett bar = make_barrett(kMods[mod_i]);
        for (int jc = 0; jc < n; jc += NR) {
            for (int pc = 0; pc < k; pc += KC) {
                pack_panel(b + pc * n + jc, n, packed);
                for (int ic = 0; ic < m; ic += MR) {
                    micro_tile(
                        a + ic * k + pc,
                        k,
                        packed,
                        slice_ptr + ic * n + jc,
                        n,
                        bar);
                }
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            uint32_t residue[14];
            for (int mod_i = 0; mod_i < 14; ++mod_i) {
                residue[mod_i] = residues[mod_i * slice + i * n + j];
            }
            c[i * n + j] = crt14(residue);
        }
    }
}

extern "C" float bench_ozaki(
    const uint8_t *a, const uint8_t *b, uint64_t *c, int m, int n, int k) {
    const size_t residue_bytes = sizeof(uint32_t) * static_cast<size_t>(14 * m * n);
    const size_t packed_elems = static_cast<size_t>(KC / 4) * static_cast<size_t>(NR);
    uint32_t *residues = static_cast<uint32_t *>(
        std::aligned_alloc(64, (residue_bytes + 63u) & ~size_t{63}));
    uint32_t *packed = static_cast<uint32_t *>(
        std::aligned_alloc(64, (packed_elems * sizeof(uint32_t) + 63u) & ~size_t{63}));
    auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < /*REPS*/; ++rep) {
        rgsm_ozaki(a, b, c, m, n, k, residues, packed);
        asm volatile("" ::: "memory");
    }
    auto t1 = std::chrono::steady_clock::now();
    std::free(residues);
    std::free(packed);
    return std::chrono::duration<float, std::milli>(t1 - t0).count();
}
"""

# chrono header is required. It is included here, after the push/pop block,
# by splicing it into CPU_SOURCE. Kept next to the replacement so the kernel
# text stays a plain string (no format-brace collisions).
CPU_SOURCE = CPU_SOURCE.replace(
    "#include <cstring>\n",
    "#include <cstring>\n#include <chrono>\n",
    1,
)


def _cpu_source(reps: int, lossy: bool) -> str:
    text = CPU_SOURCE.replace("/*REPS*/", str(reps))
    if lossy:
        text = "#define LOSSY_BARRETT 1\n" + text
    return text


GPU_SOURCE = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ unsigned barrett_reduce(unsigned x, unsigned p, unsigned mu, int shift) {
    const unsigned long long q = (static_cast<unsigned long long>(x) * mu) >> shift;
    const unsigned long long qp = q * p;
    unsigned r = static_cast<unsigned>(static_cast<unsigned long long>(x) - qp);
#ifdef LOSSY_BARRETT
    if (r >= p) {
        r -= p;
    }
    return r;
#else
    while (r >= p) {
        r -= p;
    }
    return r;
#endif
}

__device__ __forceinline__ unsigned mod_small(
    unsigned long long lo, unsigned long long hi, unsigned m) {
    unsigned two64 = 1u;
    for (int i = 0; i < 64; ++i) {
        two64 = (two64 * 2u) % m;
    }
    return static_cast<unsigned>((lo % m + (hi % m) * two64) % m);
}

__device__ __forceinline__ void mul_u32(
    unsigned long long &lo, unsigned long long &hi, unsigned factor) {
    const unsigned long long mask = 0xffffffffull;
    const unsigned long long lo0 = lo & mask;
    const unsigned long long lo1 = lo >> 32;
    const unsigned long long hi0 = hi & mask;
    const unsigned long long hi1 = hi >> 32;
    const unsigned long long p0 = lo0 * factor;
    const unsigned long long p1 = lo1 * factor;
    const unsigned long long p2 = hi0 * factor;
    const unsigned long long p3 = hi1 * factor;
    const unsigned long long c0 = p0 & mask;
    const unsigned long long s1 = (p0 >> 32) + (p1 & mask);
    const unsigned long long c1 = s1 & mask;
    const unsigned long long s2 = (p1 >> 32) + (s1 >> 32) + (p2 & mask);
    const unsigned long long c2 = s2 & mask;
    const unsigned long long s3 = (p2 >> 32) + (s2 >> 32) + (p3 & mask);
    const unsigned long long c3 = s3 & mask;
    lo = c0 | (c1 << 32);
    hi = c2 | (c3 << 32);
}

__device__ __forceinline__ unsigned mod_inv(unsigned a, unsigned m) {
    int t = 0;
    int new_t = 1;
    int r = static_cast<int>(m);
    int new_r = static_cast<int>(a % m);
    while (new_r != 0) {
        const int q = r / new_r;
        const int tmp_t = new_t;
        new_t = t - q * new_t;
        t = tmp_t;
        const int tmp_r = new_r;
        new_r = r - q * new_r;
        r = tmp_r;
    }
    if (t < 0) {
        t += static_cast<int>(m);
    }
    return static_cast<unsigned>(t);
}

__device__ __forceinline__ unsigned long long crt14(const unsigned residue[14]) {
    const unsigned mods[14] = {
        256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197
    };
    unsigned long long x_lo = residue[0];
    unsigned long long x_hi = 0;
    unsigned long long m_lo = mods[0];
    unsigned long long m_hi = 0;
#if CRT_UNROLL == 1
#pragma unroll 1
#elif CRT_UNROLL == 2
#pragma unroll 2
#elif CRT_UNROLL == 4
#pragma unroll 4
#endif
    for (int i = 1; i < 14; ++i) {
        const unsigned modulus = mods[i];
        const unsigned current = mod_small(x_lo, x_hi, modulus);
        const unsigned mixed = mod_small(m_lo, m_hi, modulus);
        const unsigned inverse = mod_inv(mixed, modulus);
        const unsigned diff = (residue[i] + modulus - current) % modulus;
        const unsigned term = static_cast<unsigned>(
            (static_cast<unsigned long long>(diff) * inverse) % modulus);
        unsigned long long p_lo = m_lo;
        unsigned long long p_hi = m_hi;
        mul_u32(p_lo, p_hi, term);
        const unsigned long long sum_lo = x_lo + p_lo;
        const unsigned long long carry = sum_lo < x_lo ? 1ull : 0ull;
        x_hi = x_hi + p_hi + carry;
        x_lo = sum_lo;
        mul_u32(m_lo, m_hi, modulus);
    }
    return x_lo;
}

extern "C" __global__ void ozaki2_crt(
    const uint8_t *A, const uint8_t *B, uint64_t *C, int m, int n, int k) {
    const unsigned mods[14] = {
        256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197
    };
    const int tile_i = static_cast<int>(blockIdx.y) * BLOCK_M;
    const int tile_j = static_cast<int>(blockIdx.x) * BLOCK_N;
    const int tile_elems = BLOCK_M * BLOCK_N;
    for (int e = static_cast<int>(threadIdx.x); e < tile_elems; e += static_cast<int>(blockDim.x)) {
        const int li = e / BLOCK_N;
        const int lj = e - li * BLOCK_N;
        const int i = tile_i + li;
        const int j = tile_j + lj;
        if (i >= m || j >= n) {
            continue;
        }
        unsigned residues[14];
#if CRT_UNROLL == 1
#pragma unroll 1
#elif CRT_UNROLL == 2
#pragma unroll 2
#elif CRT_UNROLL == 4
#pragma unroll 4
#endif
        for (int s = 0; s < 14; ++s) {
            unsigned p;
            unsigned mu;
            int shift;
#ifdef LOSSY_BARRETT
            p = mods[s] >> 1;
            if (p < 2u) {
                p = 2u;
            }
            shift = 16;
            mu = (1u << 16) / p;
#else
            p = mods[s];
            shift = 32;
            mu = static_cast<unsigned>((1ull << 32) / p);
#endif
            unsigned acc = 0;
            unsigned partial = 0;
            for (int kk = 0; kk < k; ++kk) {
                partial += static_cast<unsigned>(A[i * k + kk])
                    * static_cast<unsigned>(B[kk * n + j]);
                if (((kk + 1) % K_CHUNK) == 0) {
                    const unsigned reduced = barrett_reduce(partial, p, mu, shift);
                    acc = barrett_reduce(acc + reduced, p, mu, shift);
                    partial = 0;
                }
            }
            if (partial != 0u) {
                const unsigned reduced = barrett_reduce(partial, p, mu, shift);
                acc = barrett_reduce(acc + reduced, p, mu, shift);
            }
            residues[s] = acc;
        }
        C[static_cast<size_t>(i) * static_cast<size_t>(n)
            + static_cast<size_t>(j)] = crt14(residues);
    }
}
"""


def _gpu_source(lossy: bool) -> str:
    if lossy:
        return "#define LOSSY_BARRETT 1\n" + GPU_SOURCE
    return GPU_SOURCE


def _verify_exact(expected, actual, **_kwargs) -> bool:
    exp = expected[2]
    got = actual[2]
    if exp is None or got is None:
        return False
    return bool(np.array_equal(np.asarray(exp), np.asarray(got)))


def _valid_profiles(results, keys: tuple[str, ...]) -> list[dict]:
    valid = []
    for row in results:
        if not isinstance(row, dict) or "__error__" in row:
            continue
        timing = row.get("time")
        if not isinstance(timing, (int, float)) or isinstance(timing, bool):
            continue
        if not math.isfinite(float(timing)) or float(timing) <= 0.0:
            continue
        valid.append({key: int(row[key]) for key in keys} | {"time_ms": float(timing)})
    return valid


def _in_temp(fn):
    orig = pathlib.Path.cwd()
    with tempfile.TemporaryDirectory(prefix="rgsm_kt_") as tmp:
        os.chdir(tmp)
        try:
            return fn()
        finally:
            os.chdir(orig)


def _compile_cpu(source: str, mr: int, nr: int, kc: int) -> pathlib.Path:
    seq = getattr(_compile_cpu, "seq", 0) + 1
    _compile_cpu.seq = seq
    src = pathlib.Path.cwd() / f"oz_{seq}.cc"
    so = pathlib.Path.cwd() / f"oz_{seq}.so"
    header = f"#define MR {mr}\n#define NR {nr}\n#define KC {kc}\n#define kernel_tuner 1\n"
    src.write_text(header + source, encoding="utf-8")
    proc = subprocess.run(
        [_gxx(), "-fPIC", "-shared", str(src), "-o", str(so), *NATIVE_FLAGS],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    return so


def _run_ozaki_wasm(
    source: str, mr: int, nr: int, kc: int, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, float, pathlib.Path]:
    """Compile one tile with emcc, run it under Node, and return (C, milliseconds, source path)."""
    seq = getattr(_run_ozaki_wasm, "seq", 0) + 1
    _run_ozaki_wasm.seq = seq
    work = pathlib.Path.cwd()
    header = f"#define MR {mr}\n#define NR {nr}\n#define KC {kc}\n#define kernel_tuner 1\n"
    m, k = a.shape
    n = b.shape[1]
    a_path = work / f"oz_a_{seq}.bin"
    b_path = work / f"oz_b_{seq}.bin"
    c_path = work / f"oz_c_{seq}.bin"
    a_path.write_bytes(np.ascontiguousarray(a, dtype=np.uint8).tobytes())
    b_path.write_bytes(np.ascontiguousarray(b, dtype=np.uint8).tobytes())
    harness = r"""
#include <stdio.h>
#include <stdlib.h>
extern "C" float bench_ozaki(
    const uint8_t *a, const uint8_t *b, uint64_t *c, int m, int n, int k);
int main(int argc, char **argv) {
    int m = atoi(argv[1]);
    int n = atoi(argv[2]);
    int k = atoi(argv[3]);
    FILE *af = fopen(argv[4], "rb");
    FILE *bf = fopen(argv[5], "rb");
    uint8_t *a = (uint8_t *)malloc((size_t)m * (size_t)k);
    uint8_t *b = (uint8_t *)malloc((size_t)k * (size_t)n);
    uint64_t *c = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)m * (size_t)n);
    if (!af || !bf || !a || !b || !c) return 2;
    if (fread(a, 1, (size_t)m * (size_t)k, af) != (size_t)m * (size_t)k) return 3;
    if (fread(b, 1, (size_t)k * (size_t)n, bf) != (size_t)k * (size_t)n) return 3;
    fclose(af);
    fclose(bf);
    float ms = bench_ozaki(a, b, c, m, n, k);
    FILE *cf = fopen(argv[6], "wb");
    if (!cf || fwrite(c, sizeof(uint64_t), (size_t)m * (size_t)n, cf)
        != (size_t)m * (size_t)n) return 4;
    fclose(cf);
    printf("%.9g\n", (double)ms);
    return 0;
}
"""
    js = work / f"oz_{seq}.js"
    compile_js(header + source + harness, js)
    text = run_js(
        js,
        [str(m), str(n), str(k), str(a_path), str(b_path), str(c_path)],
    )
    elapsed = float(text.splitlines()[-1])
    got = np.frombuffer(c_path.read_bytes(), dtype=np.uint64).reshape(m, n).copy()
    return got, elapsed, js.with_suffix(".cc")


def _smoke_cpu_wasm() -> None:
    check_wide_crt()
    m, n, k = CPU_SHAPE
    a, b = make_factors(m, n, k)
    ref = reference_product(a, b)

    got, elapsed, src = _run_ozaki_wasm(_cpu_source(1, False), 4, 8, 64, a, b)
    print(f"smoke_one_rep_ms={elapsed:.3f}")
    if not np.array_equal(got, ref):
        mismatch = int(np.count_nonzero(got != ref))
        raise SystemExit(f"smoke: accurate CRT GEMM mismatched {mismatch} entries")
    lossy, _lossy_ms, _lossy_src = _run_ozaki_wasm(_cpu_source(1, True), 4, 8, 64, a, b)
    if np.array_equal(lossy, ref):
        raise SystemExit("smoke: truncated-modulus Barrett kernel was not rejected")
    ir = emit_llvm(src, src.with_suffix(".ll"))
    if "vpdpbusd" in ir:
        raise SystemExit("smoke: wasm microkernel contains vpdpbusd")
    if "wasm32-unknown-emscripten" not in ir and "wasm32" not in ir:
        raise SystemExit("smoke: kernel IR is not wasm32")
    print("smoke_ok")


def _smoke_cpu_native() -> None:
    check_wide_crt()
    m, n, k = CPU_SHAPE
    a, b = make_factors(m, n, k)
    ref = reference_product(a, b)
    import ctypes

    def call(lossy: bool) -> tuple[np.ndarray, float]:
        so = _compile_cpu(_cpu_source(1, lossy), 4, 8, 64)
        lib = ctypes.CDLL(str(so))
        fn = lib.bench_ozaki
        fn.restype = ctypes.c_float
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        out = np.zeros((m, n), dtype=np.uint64)
        elapsed = float(
            fn(
                np.ascontiguousarray(a).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                np.ascontiguousarray(b).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                m,
                n,
                k,
            )
        )
        return out, elapsed

    got, elapsed = call(False)
    print(f"smoke_one_rep_ms={elapsed:.3f}")
    if not np.array_equal(got, ref):
        mismatch = int(np.count_nonzero(got != ref))
        raise SystemExit(f"smoke: accurate CRT GEMM mismatched {mismatch} entries")
    lossy, _lossy_ms = call(True)
    if np.array_equal(lossy, ref):
        raise SystemExit("smoke: truncated-modulus Barrett kernel was not rejected")
    asm = pathlib.Path.cwd() / "oz_vnni.s"
    src = pathlib.Path.cwd() / "oz_1.cc"
    listed = subprocess.run(
        [_gxx(), "-S", "-fPIC", "-o", str(asm), str(src), *NATIVE_FLAGS],
        capture_output=True,
        text=True,
    )
    if listed.returncode != 0:
        raise RuntimeError(listed.stderr)
    if "vpdpbusd" not in asm.read_text(encoding="utf-8", errors="replace"):
        raise SystemExit("smoke: compiled microkernel does not contain vpdpbusd")
    print("smoke_ok")


def smoke_cpu() -> None:
    if _USE_WASM:
        _smoke_cpu_wasm()
    else:
        _smoke_cpu_native()


def _summarize(profiles: list[dict]) -> dict:
    def sort_key(row: dict) -> tuple:
        return (row["time_ms"], row["MR"], row["NR"], row["KC"])

    best = min(profiles, key=sort_key)
    untuned = next(
        row
        for row in profiles
        if row["MR"] == UNTUNED_CPU["MR"]
        and row["NR"] == UNTUNED_CPU["NR"]
        and row["KC"] == UNTUNED_CPU["KC"]
    )
    ordered = sorted(profiles, key=lambda row: (row["MR"], row["NR"], row["KC"]))
    return {
        "untuned": untuned,
        "tuned": best,
        "speedup_vs_untuned": untuned["time_ms"] / best["time_ms"],
        "profiles_verified": len(ordered),
        "profiles": ordered,
    }


def _ozaki_ms(a, b, ref, mr: int, nr: int, kc: int, lossy: bool) -> float | None:
    got, elapsed, _src = _run_ozaki_wasm(_cpu_source(CPU_REPS, lossy), mr, nr, kc, a, b)
    if not np.array_equal(got, ref):
        return None
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        return None
    return elapsed


def _tune_cpu(kt, a, b, ref, tune_params, lossy: bool):
    m, n = ref.shape
    k = a.shape[1]
    out = np.zeros((m, n), dtype=np.uint64)
    return kt.tune_kernel(
        "bench_ozaki",
        _cpu_source(CPU_REPS, lossy),
        problem_size=(1,),
        arguments=[a, b, out, np.int32(m), np.int32(n), np.int32(k)],
        tune_params=tune_params,
        lang="C",
        compiler="g++",
        compiler_options=NATIVE_FLAGS,
        answer=[None, None, ref, None, None, None],
        verify=_verify_exact,
        iterations=5,
        quiet=True,
        parallel=False,
    )


def _run_cpu_native() -> dict:
    try:
        import kernel_tuner as kt
    except ImportError:
        print("kernel_tuner not installed", file=sys.stderr)
        raise SystemExit(2) from None
    check_wide_crt()
    m, n, k = CPU_SHAPE
    a, b = make_factors(m, n, k)
    ref = reference_product(a, b)
    hardware = hardware_fingerprint()

    def sweep():
        try:
            lossy_results, _env = _tune_cpu(
                kt, a, b, ref, {"MR": [4], "NR": [8], "KC": [64]}, lossy=True
            )
        except RuntimeError as exc:
            if "verification failed" not in str(exc):
                raise
            rejected = True
        else:
            rejected = len(_valid_profiles(lossy_results, ("MR", "NR", "KC"))) == 0
        if not rejected:
            raise RuntimeError("lossy truncated-modulus Barrett GEMM was not rejected")
        results, _env = _tune_cpu(
            kt,
            a,
            b,
            ref,
            {"MR": list(MR_CHOICES), "NR": list(NR_CHOICES), "KC": list(KC_CHOICES)},
            lossy=False,
        )
        profiles = _valid_profiles(results, ("MR", "NR", "KC"))
        expected = len(MR_CHOICES) * len(NR_CHOICES) * len(KC_CHOICES)
        if len(profiles) != expected:
            raise RuntimeError(f"expected {expected} verified Ozaki profiles, got {len(profiles)}")
        return rejected, _summarize(profiles)

    rejected, summary = _in_temp(sweep)
    tuned = summary["tuned"]
    print(
        f"ozaki cpu verified={summary['profiles_verified']} "
        f"untuned_ms={summary['untuned']['time_ms']:.4f} "
        f"tuned_MR={tuned['MR']} tuned_NR={tuned['NR']} tuned_KC={tuned['KC']} "
        f"tuned_ms={tuned['time_ms']:.4f} speedup={summary['speedup_vs_untuned']:.4f}"
    )
    print(f"negative_control_rejected={str(rejected).lower()}")
    return {
        "kind": "ozaki2_crt",
        "backend": "cpu",
        "hardware": hardware,
        "compiler": "g++",
        "compiler_flags": NATIVE_FLAGS,
        "negative_control_rejected": rejected,
        "moduli": list(MODULI),
        "s": S_MODULI,
        "m": m,
        "n": n,
        "k": k,
        "oracle": "crt_s14_integer_gemm",
        **summary,
    }


def _run_cpu_wasm() -> dict:
    check_wide_crt()
    m, n, k = CPU_SHAPE
    a, b = make_factors(m, n, k)
    ref = reference_product(a, b)
    hardware = hardware_fingerprint()
    hardware["kernel_target"] = "wasm32-unknown-emscripten"
    hardware["isa_path"] = "wasm32-scalar"

    def sweep():
        if _ozaki_ms(a, b, ref, 4, 8, 64, True) is not None:
            raise RuntimeError("lossy truncated-modulus Barrett GEMM was not rejected")
        profiles = []
        for mr in MR_CHOICES:
            for nr in NR_CHOICES:
                for kc in KC_CHOICES:
                    elapsed = _ozaki_ms(a, b, ref, mr, nr, kc, False)
                    if elapsed is None:
                        continue
                    profiles.append({"MR": mr, "NR": nr, "KC": kc, "time_ms": elapsed})
        expected = len(MR_CHOICES) * len(NR_CHOICES) * len(KC_CHOICES)
        if len(profiles) != expected:
            raise RuntimeError(f"expected {expected} verified Ozaki profiles, got {len(profiles)}")
        return True, _summarize(profiles)

    rejected, summary = _in_temp(sweep)
    tuned = summary["tuned"]
    print(
        f"ozaki cpu verified={summary['profiles_verified']} "
        f"untuned_ms={summary['untuned']['time_ms']:.4f} "
        f"tuned_MR={tuned['MR']} tuned_NR={tuned['NR']} tuned_KC={tuned['KC']} "
        f"tuned_ms={tuned['time_ms']:.4f} speedup={summary['speedup_vs_untuned']:.4f}"
    )
    print(f"negative_control_rejected={str(rejected).lower()}")
    return {
        "kind": "ozaki2_crt",
        "backend": "cpu",
        "hardware": hardware,
        "compiler": "emcc",
        "compiler_flags": WASM_FLAGS,
        "target": "wasm32-unknown-emscripten",
        "negative_control_rejected": rejected,
        "moduli": list(MODULI),
        "s": S_MODULI,
        "m": m,
        "n": n,
        "k": k,
        "oracle": "crt_s14_integer_gemm",
        **summary,
    }


def run_cpu() -> dict:
    if _USE_WASM:
        return _run_cpu_wasm()
    return _run_cpu_native()


def run_gpu(arch: str) -> dict:
    try:
        import kernel_tuner as kt
    except ImportError:
        print("kernel_tuner not installed", file=sys.stderr)
        raise SystemExit(2) from None
    check_wide_crt()
    m, n, k = GPU_SHAPE
    a, b = make_factors(m, n, k)
    ref = reference_product(a, b)
    compiler_options = ["-std=c++17", "--fmad=false", f"-arch={arch}"]

    def tune(lossy: bool, params: dict):
        out = np.zeros((m, n), dtype=np.uint64)
        return kt.tune_kernel(
            "ozaki2_crt",
            _gpu_source(lossy),
            problem_size=(n, m),
            grid_div_x=["BLOCK_N"],
            grid_div_y=["BLOCK_M"],
            arguments=[a, b, out, np.int32(m), np.int32(n), np.int32(k)],
            tune_params=params,
            lang="CUDA",
            compiler_options=compiler_options,
            block_size_names=None,
            answer=[None, None, ref, None, None, None],
            verify=_verify_exact,
            iterations=7,
            quiet=True,
            parallel=False,
        )

    try:
        lossy_results, _env = tune(
            True,
            {"BLOCK_M": [32], "BLOCK_N": [32], "K_CHUNK": [32], "CRT_UNROLL": [1]},
        )
    except RuntimeError as exc:
        if "verification failed" not in str(exc):
            raise
        rejected = True
    else:
        rejected = (
            len(_valid_profiles(lossy_results, ("BLOCK_M", "BLOCK_N", "K_CHUNK", "CRT_UNROLL")))
            == 0
        )
    if not rejected:
        raise RuntimeError("lossy GPU Barrett/truncated-modulus kernel was not rejected")
    results, env = tune(
        False,
        {
            "BLOCK_M": list(BLOCK_M_CHOICES),
            "BLOCK_N": list(BLOCK_N_CHOICES),
            "K_CHUNK": list(K_CHUNK_CHOICES),
            "CRT_UNROLL": list(CRT_UNROLL_CHOICES),
        },
    )
    profiles = _valid_profiles(results, ("BLOCK_M", "BLOCK_N", "K_CHUNK", "CRT_UNROLL"))
    if not profiles:
        raise RuntimeError("no GPU Ozaki profile passed the CRT gate")
    best = min(
        profiles,
        key=lambda row: (
            row["time_ms"],
            row["BLOCK_M"],
            row["BLOCK_N"],
            row["K_CHUNK"],
            row["CRT_UNROLL"],
        ),
    )
    return {
        "kind": "ozaki2_crt",
        "backend": "gpu",
        "arch": arch,
        "negative_control_rejected": rejected,
        "moduli": list(MODULI),
        "s": S_MODULI,
        "m": m,
        "n": n,
        "k": k,
        "device": env,
        "profiles_verified": len(profiles),
        "tuned": best,
        "profiles": sorted(
            profiles,
            key=lambda row: (row["BLOCK_M"], row["BLOCK_N"], row["K_CHUNK"], row["CRT_UNROLL"]),
        ),
    }


def main() -> int:
    global _USE_WASM
    parser = argparse.ArgumentParser(
        description="Tune Ozaki-II s=14 CRT GEMM tiles under an exact CRT gate."
    )
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument(
        "--wasm",
        action="store_true",
        help="Compile the CPU tile with em++ and Node. The default is g++ -O3 -march=native.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="CPU only: one accurate tile, one lossy tile, and the native VNNI or wasm32 check.",
    )
    parser.add_argument(
        "--arch", default="sm_120", help="nvcc arch for --backend gpu (sm_120 or sm_80)."
    )
    cli = parser.parse_args()
    _USE_WASM = cli.wasm
    if cli.smoke:
        if cli.backend != "cpu":
            print(
                "--smoke is the host CRT/VNNI check; GPU execution is --backend gpu",
                file=sys.stderr,
            )
            return 2
        _in_temp(smoke_cpu)
        return 0
    payload = run_cpu() if cli.backend == "cpu" else run_gpu(cli.arch)
    text = json.dumps(payload, indent=2) + "\n"
    if cli.out is not None:
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        cli.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

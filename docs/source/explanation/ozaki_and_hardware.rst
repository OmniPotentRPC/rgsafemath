==========================================================
Ozaki Scheme II, FP64 Emulation, and Hardware Instructions
==========================================================


This page answers three questions about ``rgsafemath`` on AI GPUs and clusters.
Target GPUs include NVIDIA L40S and RTX 5070 with 1:64 native FP64 throughput:

1. **Is rgsafemath just FP64 emulation?**

2. **How does Layer 7 differ from standard floating-point Ozaki Scheme II?**

3. **Which non-MMA hardware instructions are supported?**
   Which kernels bypass the 1:64 FP64 pipe vs native non-contracted FP64?

.. _two-buckets:

Short answer: two distinct buckets
----------------------------------

``rgsafemath`` is **not** just FP64 matrix emulation.
Six of its seven layers run natively without modular emulation.
They cover SIMD EFTs, rank-invariant ``ReproAcc``, and Sollya/AAA-Mobius kernels.
They also include Kahan/SIAM (``siam.rs``), interval oracles, and HPC/ML/AD APIs.
Modular INT8 emulation lives in Layer 7 (``Q16.112`` CRT GEMM and GPU Cholesky).
Layer 7 solves 1:64 FP64 bottlenecks and cross-vendor bit-exact parity.
Its 106-bit double-double GEMM beats FP64 software DD even on A100 and MI210.

On 1:64-FP64 AI GPUs such as NVIDIA L40S or RTX 5070, support has two buckets:

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Bucket 1: Bypasses 1:64 FP64
      :class-card: sd-border-warning

      .. raw:: html

         <p><span class="rgsm-badge rgsm-badge-bypass">INT8 / INT64 / FP32-L2 PATH</span></p>

      - **INT8 matrix units**: NVIDIA ``IMMA``, AMD CDNA2 ``MFMA``, Intel Xeon
        **AMX** (``_tile_dpbssd``), AMD Zen 5 **AVX-512 VNNI** (``vpdpbusd``),
        and CPU AVX-512F/AVX2 integer ``vpmuludq`` + ``vpaddq``.
      - **Full-rate INT32/INT64 ALU + bit-ops**: zero-FP64-loop 128-bit
        ``Q16.112`` CRT with 39-bit Barrett reduction (``__umul64hi``,
        ``__clzll``, zero ``%``/``/``) and 67-limb ``int64`` ``ReproAcc``
        superaccumulators (zero FP64 in ``repro_sum``).
      - **Full-rate FP32 FMA + uint64 bit-packing**: overflow/underflow-free
        Cauchy-Schwarz :math:`L_2` norm scaling (FP64 fallback only near
        power-of-two ``frexp`` boundaries or subnormals).
      - **Higher-level linear algebra**: GPU-resident blocked Cholesky lowers
        its :math:`O(N^3)` trailing SYRK and panel TRSM onto INT8 MMA + fused
        lower-triangle ``Q16.112`` CRT.

   .. grid-item-card:: Bucket 2: Native Non-Contracted FP64
      :class-card: sd-border-primary

      .. raw:: html

         <p><span class="rgsm-badge rgsm-badge-native">NATIVE --fmad=false FP64</span></p>

      - **Vector elementary & special functions** (``erfcx``, ``erfc``, ``erf``,
        ``exp``, ``expm1``, ``ln``, ``atan``, ``lambert_w0/wm1``, ``phi1/2``,
        ``sinpi/cospi``, ``log_sum_exp``), compensated ``sum2``/``dot2``, and
        Kahan/SIAM ``siam.rs`` primitives.
      - **Honest caveat on L40S / RTX 5070**: these are *not* INT8- or
        FP32-emulated today. On GPU they execute explicit non-contracted FP64
        (``__dadd_rn`` / ``__dmul_rn`` / ``__fma_rn``, ``--fmad=false``); on CPU
        they run native FP64 SIMD (AVX-512F, AVX2+FMA, NEON, Google Highway
        SSE4..SVE2/RVV).
      - **Goal**: 0-bit CPU == GPU determinism and ``erfcx <= 0.5074 ULP``; ``ln1p`` observed maximum is 1.7650 ULP
        without vendor ``libm``/SFU drift, rather than bypassing 1:64 FP64.

.. figure:: /_static/ozaki-two-bucket-arch.svg
   :alt: rgsafemath two-bucket hardware dispatch architecture diagram
   :class: rgsm-figure

   Two-bucket hardware dispatch in ``rgsafemath``: Bucket 1 routes
   :math:`O(N^3)` matrix algebra, ``Q16.112`` Barrett39 CRT reconstruction,
   GPU-resident blocked Cholesky, and ``ReproAcc`` reductions off the 1:64 FP64
   pipe; Bucket 2 executes explicit non-contracted FP64 (``--fmad=false``) for
   0-bit CPU == GPU determinism at ``erfcx <= 0.5074 ULP``; ``ln1p`` observed maximum is 1.7650 ULP.

.. _ozaki-diff:

How rgsafemath differs from standard Ozaki Scheme II
----------------------------------------------------

Layer 7 builds on Ozaki, Uchino, and Imamura's RNS GEMM framework.
See :cite:`ozakiOzakiSchemeIi2025` for the Residue Number System base.
It scales rows and columns by exact powers of two.
Inputs quantize into signed ``int8`` residues modulo coprime :math:`m_r \le 256`.
Batched INT8 GEMM feeds Chinese Remainder Theorem (CRT) reconstruction.

Standard Ozaki Scheme II runs CRT accumulation in FP64 or double-double.
Rounding uses ``rint``, ``ldexp``, and ``fma`` in floating point.
That creates two problems in practice:

1. **1:64 FP64 bottleneck returns inside CRT**: FP64 is throttled on AI GPUs.
   This hits Ada (L40S), Turing (TITAN RTX), and Blackwell (RTX 5070).
   An FP64 CRT loop stalls on that pipe despite full-speed INT8 tensor cores.

2. **Not bit-exact across architectures**: FP CRT rounding allows 1-ULP drift.
   Vendor FMA contraction and backend reduction order compound that drift.

``rgsafemath`` Layer 7 adds four extensions that eliminate both problems:

.. table::

    +------------------------------+-----------------------------------------------------+------------------------------------------------------------------------------------------------------------+
    | Dimension                    | Standard Ozaki Scheme II (FP CRT)                   | ``rgsafemath`` (``Q16.112`` Layer 7)                                                                       |
    +==============================+=====================================================+============================================================================================================+
    | CRT inner ``r``-loop         | ``double`` / DD ``fma`` + ``rint`` (hits 1:64 FP64) | Pure ``INT32`` / ``INT64`` ``Q16.112`` + 39-bit Barrett (0 FP64, 0 ``%`` and ``/``)                        |
    +------------------------------+-----------------------------------------------------+------------------------------------------------------------------------------------------------------------+
    | High-``s`` DD (``s=20..24``) | Risk of ``int64`` quantization overflow             | Exact IEEE-754 bit extraction + ``pow2_mod`` (zero overflow)                                               |
    +------------------------------+-----------------------------------------------------+------------------------------------------------------------------------------------------------------------+
    | Cross-vendor parity          | Backend-dependent FP CRT rounding                   | 0-bit identical across 8 architectures & 3 vendors (CUDA/HIP/AMX/VNNI)                                     |
    +------------------------------+-----------------------------------------------------+------------------------------------------------------------------------------------------------------------+
    | Norm scaling                 | :math:`L_\infty` or unguarded FP :math:`L_2`        | Overflow/underflow-free Cauchy-Schwarz :math:`L_2` (+8.59 bits, ``1e-315`` to ``1e200``)                   |
    +------------------------------+-----------------------------------------------------+------------------------------------------------------------------------------------------------------------+
    | Kahan failure guards         | Omitted (silent NaN/spread failure)                 | Exact NaN/Inf fallback, 1-pass :math:`[C_\downarrow, C_\uparrow]`, hybrid Ozaki-I/II split                 |
    +------------------------------+-----------------------------------------------------+------------------------------------------------------------------------------------------------------------+
    | Library scope                | Standalone GEMM                                     | 1 of 7 layers (SIMD EFTs, ``ReproAcc``, erfcx <= 0.5074 ULP; ln1p observed max 1.7650 ULP, SIAM, Cholesky) |
    +------------------------------+-----------------------------------------------------+------------------------------------------------------------------------------------------------------------+

**Why ``Q16.112`` is 0-bit identical everywhere.**
Inside the modulus loop :math:`r = 0, \dots, s - 1`, the CRT sum is exact 128-bit.
It uses signed fixed-point (``int64_t acc_hi`` is the Q16.48 high limb;
``uint64_t acc_lo`` holds the low 64 fraction bits).
Reduction uses 39-bit Barrett ``(int64 * B_r) >> 39`` and ``__umul64hi``.
``(acc_hi << 16) >> 16`` is only the signed high 48 fraction bits, in
``[-0.5, 0.5)`` at weight ``2^-48``, after the top 16 integer bits are dropped.
``acc_lo`` is not part of that sign extension.
There are zero FP64 ops, zero integer div/mod, and zero ``rint`` in the ``r``-loop.
The default round-to-nearest pack (``C_lo`` null and RN) is exactly 5 FP64 ops,
and one ``double``.
Extreme scales, directed rounding, interval output, and the ``s = 24`` 106-bit
``dd64`` pair use the separate double-double ``ldexp`` packer.
Quantization uses deterministic IEEE-754 bit extraction.
FP contraction is off (``--fmad=false`` / ``-ffp-contract=off``).
Every backend therefore computes the exact same IEEE-754 bit pattern.

**Cauchy-Schwarz :math:`L_2` scaling and Kahan guards.**

- **Dynamic range recovery:** exponent-shifted ``uint64`` bounds track max and min.
  Bit-packed FP32 FMA accumulation recovers **+8.59 bits** of dynamic range.
  It cuts error by **16.6x** at ``s = 12`` on localized GP RBF matrices.
  Extreme scales stay exact: ``1e200 * 1e-200`` hits ``1.55e-15`` relative error.
  Subnormal ``1e-315 * 1e305`` hits ``1.16e-15`` relative error.

- **Kahan failure-mode guards:** ``NaN`` or :math:`\pm\infty` sets ``kScaleNonFinite``.
  Those rows or columns route to an exact IEEE-754 fallback.
  Finite rows pay zero overhead.
  One reconstruction pass supports directed rounding (``RN``, ``RD``, ``RU``, ``RZ``).
  It emits verified interval bounds :math:`[C_\downarrow, C_\uparrow]`.
  All 4,096/4,096 entries are enclosed.
  A 2-slice hybrid Ozaki-I + ``Q16.112`` Ozaki-II split guards wide rows.
  It defeats the 59-bit intra-row dynamic-range ("flea atop elephant") trap.
  Single-scale modular GEMM suffers 100% relative error (``1.0 -> 0.0``) there.

.. _hardware-instructions:

Complete hardware instruction matrix (beyond MMA)
-------------------------------------------------

The table below lists every ``rgsafemath`` kernel family and its instructions.
It also marks which kernels bypass the 1:64 FP64 pipe on AI/consumer GPUs:

.. table::

    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | Kernel / Stage                                                                                                                  | Hardware instructions used                                                                                                                                                                      | Bypasses 1:64 FP64?                                                                                                                                                                                                                                                                      | Implementation                                                                                                                      |
    +=================================================================================================================================+=================================================================================================================================================================================================+==========================================================================================================================================================================================================================================================================================+=====================================================================================================================================+
    | GPU INT8 GEMM                                                                                                                   | NVIDIA ``IMMA`` (``cublasGemmStridedBatchedEx``, ``8I->32I``); AMD CDNA2 ``MFMA`` (``hipblasGemmStridedBatchedEx``)                                                                             | **Yes** (22-28x L40S, 31-41x RTX 5070)                                                                                                                                                                                                                                                   | ``integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu``                                                                              |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | CPU INT8 / integer GEMM                                                                                                         | Intel AMX ``_tile_dpbssd``; AMD Zen 5 AVX-512 VNNI ``_mm512_dpbusd_epi32`` (+128 bias); Rust AVX-512F/AVX2 ``vpmuludq`` + ``vpaddq`` (6x21-bit primes)                                          | CPU (0-bit identical to GPUs)                                                                                                                                                                                                                                                            | ``rgsafemath_amx_ozaki2.cc``, ``rgsafemath_vnni_ozaki2.cc``, ``crates/rgsafemath-core/src/ozaki.rs``                                |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | ``Q16.112`` CRT & Quantize                                                                                                      | Full-rate ``INT32`` / ``INT64`` ALU: ``__umul64hi`` (64-bit Barrett), ``(int64 * B_r) >> 39`` (Barrett39), ``__clzll``, bit shifts                                                              | **Yes** (0 FP64, 0 ``%`` and ``/`` in ``r``-loop; 5 FP64 ops on the default RN pack)                                                                                                                                                                                                     | ``integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu``                                                                              |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | Cauchy-Schwarz :math:`L_2` scaling                                                                                              | ``uint64`` exponent bit-ops + full-rate FP32 ``__fmaf_rn`` (FP64 fallback only within ``5e-4`` of pow2 ``frexp`` boundary or subnormals)                                                        | **Yes** (common path)                                                                                                                                                                                                                                                                    | ``integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu``                                                                              |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | ``ReproAcc`` reductions (``repro_sum``, ``repro_dot``, PCG, MPI/UCX)                                                            | 67-limb radix-:math:`2^{32}` ``int64`` superaccumulator + GPU shared-mem ``atomicAdd``; CPU AVX-512F/AVX2 ``vpsllvq``, ``vpsrlvq``, ``vpaddq``                                                  | **Yes** for ``repro_sum`` (0 FP64). Ordinary ``repro_dot`` pairs use one ``two_prod_fma``; subnormal products and binary64 underflow or overflow, including cancellation, use the exact base-2^-2148 fallback, then one rounding. That fallback is not the 552-byte ``repro_sum`` object | ``rgsafemath_ozaki2_gpu.cu``, ``crates/rgsafemath-core/src/repro.rs``                                                               |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | GPU-resident blocked Cholesky (``gpridge`` ``1/r`` GP)                                                                          | Trailing SYRK & panel TRSM on INT8 MMA + fused lower-triangle ``Q16.112`` CRT; 64x64 diagonal panels on explicit ``__dadd_rn``, ``__ddiv_rn``, ``__dsqrt_rn`` + ``__shfl_down_sync`` warp trees | **Yes** on :math:`O(N^3)` bulk (v0.7.0 e2e: Q16.112 ``s = 14`` 167.360 ms, 2.76x vs cuSOLVER FP64 461.251 ms at ``N = 8192``, RTX 5070)                                                                                                                                                  | ``integrations/gpridge/rgsafemath_gpr_e2e_bench.cu``                                                                                |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | Special & elementary (``erfcx``, ``exp``, ``ln``, ``lambert_w``, ``phi1/2``, ``sinpi/cospi``), ``sum2`` / ``dot2``, ``siam.rs`` | Explicit non-contracted FP64 (``--fmad=false`` / ``-ffp-contract=off``, ``__dadd_rn``, ``__dmul_rn``, ``__fma_rn``); CPU AVX-512F, AVX2+FMA, NEON, Google Highway (SSE4..SVE2/RVV)              | **No** (goal: 0-bit CPU/GPU determinism & erfcx <= 0.5074 ULP; ln1p observed max 1.7650 ULP, not FP32/INT emulation)                                                                                                                                                                     | ``rgsafemath_ozaki2_gpu.cu``, ``integrations/highway/rgsafemath_highway.cc``, ``crates/rgsafemath-core/src/{special,elem,siam}.rs`` |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+

**Could vector special functions also bypass 1:64 FP64 on L40S?**
In principle, yes.
Reduced-domain polynomials can use FP32-pair (Dekker float-float) arithmetic.
64-bit fixed-point integer Horner chains also avoid the 1:64 FP64 pipe.
The trade-off is precision.
FP32-pair yields about 48 mantissa bits.
It misses a 53-bit bound of 0.5 ULP or better.
Special-function workloads include tunneling rates and GP marginal likelihoods.
Exponential integrators share the same profile: memory- or GEMM-dominated.
They are also sensitive to derivative smoothness and tail ULP accuracy.
``rgsafemath`` therefore keeps special functions on non-contracted FP64 today.
Integer emulation targets ``O(N^3)`` matrix algebra and ``ReproAcc`` reductions.

.. _cross-vendor-parity:

Verified 8-architecture, 3-vendor 0-bit parity
----------------------------------------------

The rates, speedups, and FNV-1a digests below are the v0.5.1 multi-vendor audit.
They are recorded here as that measurement, not relabeled as a later release.

All **17 verified GEMM and double-double configurations** match bit-for-bit.
They span :math:`N \in \{1024, 2048, 4096, 8192\}` and :math:`s \in \{10, 12, 14, 16\}`.
They also include :math:`N = 1024, s = 24` 106-bit double-double GEMM.
All eight architectures across NVIDIA, AMD, and Intel give identical digests.
Every output IEEE-754 bit pattern hashes to the **exact same** 64-bit FNV-1a:

.. figure:: /_static/ozaki-8arch-benchmarks.svg
   :alt: Verified 8-architecture, 3-vendor Q16.112 throughput, speedup, and Cholesky benchmarks
   :class: rgsm-figure

   Verified throughput and speedup across six GPUs (:math:`N = 8192`), two host
   CPU INT8 engines (:math:`N = 2048`), and GPU-resident ``gpridge`` blocked
   Cholesky (:math:`N = 8192`), all reproducing identical 64-bit FNV-1a bit
   digests.

.. raw:: html

   <ul>
     <li><code>N = 8192, s = 14</code> digest: <code class="rgsm-digest">0xdb1720b8bed34421</code></li>
     <li><code>N = 1024, s = 24</code> (106-bit DD) digest: <code class="rgsm-digest">0x7bf769ef7faaf5a5</code></li>
     <li>GPU-resident <code>gpridge</code> <code>1/r</code> Cholesky (<code>N = 8192, s = 14</code>, Blackwell <code>sm_120</code> == Ampere <code>sm_80</code>): factor <em>L</em> <code class="rgsm-digest">0x53483d44252c4a42</code>, weight <em>&alpha;</em> <code class="rgsm-digest">0x712f1ffe45ef66fd</code></li>
   </ul>

.. table::

    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+
    | Architecture                      | Engine / Backend     | ``s=14`` (TFLOP/s)                | ``s=10`` (TFLOP/s)            | Peak GFLOP/J  | DD (``s=24``) vs FP64-DD | Bit-diff |
    +===================================+======================+===================================+===============================+===============+==========================+==========+
    | NVIDIA H100 94GB (Hopper)         | INT8 IMMA (CUDA)     | 50.26 (1.37x)                     | 67.26 (1.83x)                 | 210.7         |                    1.78x | 0 bits   |
    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+
    | NVIDIA L40S (Ada, 1:64 FP64)      | INT8 IMMA (CUDA)     | 27.51 (22.0x)                     | 34.61 (27.7x)                 | 141.2 (12.5x) |                    35.0x | 0 bits   |
    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+
    | NVIDIA A100 40GB (Ampere)         | INT8 IMMA (CUDA)     | 20.63 (1.09x)                     | 27.30 (1.44x)                 | 128.9 (1.17x) |                    2.69x | 0 bits   |
    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+
    | NVIDIA RTX 5070 (Blackwell, 1:64) | INT8 IMMA (CUDA)     | 14.65 (30.6x)                     | 19.80 (41.3x)                 | 121.2 (16.9x) |                    54.2x | 0 bits   |
    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+
    | NVIDIA TITAN RTX (Turing, 1:32)   | INT8 IMMA (CUDA)     | 8.86 (15.7x)                      | 11.68 (20.7x)                 | 51.0 (13.7x)  |                    44.8x | 0 bits   |
    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+
    | AMD Instinct MI210 (CDNA2)        | INT8 MFMA (HIP)      | 8.88 sustained (7.64 single-shot) | 10.35                         | 53.3          |                    1.64x | 0 bits   |
    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+
    | Intel Xeon Emerald Rapids         | AMX ``TDPBSSD``      | 1.59x (``N=2048``, 9.99 TOPS)     | 1.73x (``N=2048``, 8.62 TOPS) | --            |                    exact | 0 bits   |
    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+
    | AMD Ryzen 9 9950X (Zen 5)         | AVX-512 ``VPDPBUSD`` | 0.89x (``N=2048``, 6.30 TOPS)     | 1.41x (``N=2048``, 6.37 TOPS) | --            |                    exact | 0 bits   |
    +-----------------------------------+----------------------+-----------------------------------+-------------------------------+---------------+--------------------------+----------+

.. _v070-e2e-nvrtc:

v0.7.0 end-to-end GP Cholesky, Cauchy-Schwarz ``s = 12``, and NVRTC
-------------------------------------------------------------------

``benchmarks/results/gpridge_e2e_rtx5070.json`` logs ``N = 1040``, ``2048``, ``4096``.
``benchmarks/results/gpridge_e2e_n8192_rtx5070.json`` logs ``N = 8192``.
Both are DD-verified RTX 5070 (``sm_120``, CUDA 13.4, 14 RHS) end-to-end runs.
Baselines are cuSOLVER FP64 and RIKEN GEMMul8.
All 52 method rows return ``info`` 0 and
``mean_err_within_half`` true, including ``goal_cert_s8`` at every size.
Certified Cauchy-Schwarz scaling tightened Q16.112 ``s = 12`` ``max_mean_err`` to
``5.864e-13``, ``2.022e-13``, ``7.371e-12``, and ``1.157e-12``.
Against the previous ``N = 1040``, ``2048``, and ``4096`` receipt (``2.865e-11``,
``1.322e-11``, ``6.325e-10``) that is 49x-86x.
At ``N = 8192``, Q16.112 ``s = 14`` is 167.360 ms with ``max_mean_err`` ``1.575e-15``,
against GEMMul8 ``s = 14`` fast 189.884 ms (``1.131e-14``) and accurate 197.231 ms
(``1.270e-14``), and 2.76x faster than cuSOLVER FP64 at 461.251 ms.
Q16.112 ``s = 12`` end-to-end is 152.045 ms (``max_mean_err`` ``1.157e-12``).
That beats every GEMMul8 setting and cuSOLVER FP64.
At ``N = 8192``, ``goal_cert_crt_pcg`` takes 161.415 ms.
It beats Q16.112 ``s = 14`` and every GEMMul8 setting.
The fastest GEMMul8 row is ``s = 12`` fast at 175.232 ms.
At ``N = 4096`` those four end-to-end times are 38.501 ms (Q16.112 ``s = 14``),
71.357 ms (cuSOLVER FP64), 40.739 ms (GEMMul8 ``s = 14`` fast), and 42.353 ms
(goal-certified CRT PCG).

``integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp`` (``rgsm::nvrtc_jit``)
JIT-specializes the Q16.112 panel quantize, the Q16.112 CRT epilogue, and the
67-limb ``ReproAcc`` row sum.
``NvrtcJit`` caches PTX in a process map and on disk under
``$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx`` (or ``/tmp/rgsafemath_nvrtc_cache``).
``benchmarks/results/gpu_nvrtc_cub_rtx5070.json`` logs the RTX 5070 NVRTC runs.
Warm quantize is 1.83x-1.89x faster than AOT at ``s = 8, 10, 12, 14``.
The CRT epilogue is 1.09x-1.16x faster than AOT, with 0 mismatches.
Bandit ``speedup_vs_default`` is 1.87161725, 2.67281104, and 3.49229811 on
``(1, 1000000)``, ``(256, 4096)``, and ``(4096, 256)``.
CUB ``cub::DeviceReduce::Sum`` was tested with ``gpu_to_gpu`` determinism.
Specifically, ``cuda::execution::determinism::gpu_to_gpu`` fails cancellation.
It fails adversarial cancellation at ``n = 100000``, ``1000000``, and ``10000000``.
CUB returns ``0x0000000000000000`` with ``cub_max_abs_err`` ``1e+16``.
GPU ``ReproAcc`` stays at 0 ULP and order-invariant on every input.

``benchmarks/results/autotune_gpu_rtx5070.json`` is the RTX 5070 autotune sweep.
On ``sm_120``, the lossy negative control is rejected.
The ``ozaki2_crt`` GPU kernel (``s = 14``, ``128x128x256``) verifies 81 profiles.
Its winner is ``(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)``.
That tile runs in ``0.724 ms``.
The 67-limb GPU ``ReproAcc`` kernel (``N = 65536``) verifies 24 profiles.
Its winner is ``(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)``.
It runs in ``0.0487 ms`` and matches CPU ``repro_sum`` bit-for-bit.
Both winners are stored in ``RTX5070_SM120_PROFILE`` in ``tuned_profiles.rs``.

.. _factor-only-cholesky:

Earlier factor-only Cholesky timing
-----------------------------------

On the same inverse-distance (``1/r``) ``SexpatCF`` covariance (4-atom 12D system,
``N = 8192``, block size ``b = 256``), the earlier factor-only receipt is
**146.31 ms** at ``s = 14`` (**3.17x** versus cuSOLVER FP64 ``dpotrf`` at 464.28 ms) and
**131.60 ms** at ``s = 12`` (**3.53x**) on RTX 5070, and **96.75 ms** on A100.
That receipt is not the v0.7.0 end-to-end solve above.
Its negative log marginal likelihood relative difference is ``1.95e-9`` at
``s = 14``, with 0-bit identical :math:`L` and :math:`\alpha` across Blackwell and Ampere.
Test ill-conditioned SPD Gram matrices (:math:`\kappa = 10^2 \text{--} 10^{12}`).
FP32 loses positive-definiteness at :math:`\kappa \ge 10^8`.
``Q16.112`` at ``s = 24`` beats native FP64 Cholesky accuracy by **17x--170x**.

.. _kahan-siam:

Kahan and SIAM scalar numerical safety (``siam.rs``)
----------------------------------------------------

``rgsafemath_core::siam`` adds zero-dependency ``no_std`` scalar safety kernels.
They are exposed through Rust and the C11 ABI alongside matrix reductions.
Every defense against classical FP traps is audited against 256-bit GNU MPFR:

.. table::

    +-------------------------------------+----------------------------------------------------+--------------------------+-------------------------------+
    | Primitive (Rust / C11)              | Adversarial input                                  | Naive ``binary64`` error | ``rgsafemath`` verified error |
    +=====================================+====================================================+==========================+===============================+
    | ``solve_quadratic_real``            | Nearly-equal roots (EFT discriminant)              | ``2.55e-1``              | ``7.91e-17``                  |
    +-------------------------------------+----------------------------------------------------+--------------------------+-------------------------------+
    | ``kahan_triangle_area``             | Needle triangle (:math:`a \approx b + c`)          | ``8.27e-8``              | ``1.25e-21``                  |
    +-------------------------------------+----------------------------------------------------+--------------------------+-------------------------------+
    | ``angle_rad`` / ``acute_angle_rad`` | Tiny angle :math:`\theta = 10^{-10}` (vs ``acos``) | ``1.00`` (100% loss)     | ``3.33e-21``                  |
    +-------------------------------------+----------------------------------------------------+--------------------------+-------------------------------+
    | ``welford_stats`` / ``chan_merge``  | Large-offset variance (:math:`10^9 + \delta`)      | ``0.0`` (true: ``1.25``) | ``1.25`` (exact)              |
    +-------------------------------------+----------------------------------------------------+--------------------------+-------------------------------+
    | ``comp_horner``                     | Clustered root :math:`(x - 1)^n`                   | ``1.00`` (100% loss)     | ``0.0`` (exact)               |
    +-------------------------------------+----------------------------------------------------+--------------------------+-------------------------------+
    | ``log1mexp``                        | Near :math:`-\ln 2` crossover                      | ``2.48e-5``              | ``1.04e-16``                  |
    +-------------------------------------+----------------------------------------------------+--------------------------+-------------------------------+
    | ``mgs2_reorthogonalize``            | Lauchli matrix orthogonality                       | ``1.15e-8``              | ``5.24e-17``                  |
    +-------------------------------------+----------------------------------------------------+--------------------------+-------------------------------+

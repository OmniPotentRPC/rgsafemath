==========================================================
Ozaki Scheme II, FP64 Emulation, and Hardware Instructions
==========================================================


This page answers the three technical questions engineers ask first when
evaluating ``rgsafemath`` on AI GPUs (such as NVIDIA L40S or RTX 5070 with 1:64
native FP64 throughput) and heterogeneous CPU/GPU clusters:

1. **Is rgsafemath just FP64 emulation?**

2. **How does Layer 7 differ from standard floating-point Ozaki Scheme II?**

3. **Which hardware instructions beyond matrix-multiply-accumulate (MMA) are supported, and which kernels bypass the 1:64 FP64 pipe versus running native non-contracted FP64?**

.. _two-buckets:

Short answer: two distinct buckets
----------------------------------

``rgsafemath`` is **not** just FP64 matrix emulation.
Six of its seven layers operate natively without modular emulation: SIMD
error-free transformations (EFTs), rank-invariant ``ReproAcc`` reductions,
Sollya/AAA-Mobius special functions, Kahan/SIAM scalar safety primitives
(``siam.rs``), interval/dyadic certification, and polyglot HPC/ML/AD bindings.
Modular INT8 emulation lives in Layer 7 (``Q16.112`` CRT GEMM and GPU-resident
blocked Cholesky), where it solves **both** 1:64 FP64 throughput bottlenecks and
cross-vendor bit-exact reproducibility (including 106-bit double-double GEMM
faster than FP64 software double-double even on A100 and MI210).

When considering 1:64-FP64 AI GPUs such as NVIDIA L40S or RTX 5070, the
instruction set support splits cleanly into two buckets:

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
      - **Goal**: 0-bit CPU == GPU determinism and ``< 0.5-1 ULP`` accuracy
        without vendor ``libm``/SFU drift, rather than bypassing 1:64 FP64.

.. figure:: /_static/ozaki-two-bucket-arch.svg
   :alt: rgsafemath two-bucket hardware dispatch architecture diagram
   :class: rgsm-figure

   Two-bucket hardware dispatch in ``rgsafemath``: Bucket 1 routes
   :math:`O(N^3)` matrix algebra, ``Q16.112`` Barrett39 CRT reconstruction,
   GPU-resident blocked Cholesky, and ``ReproAcc`` reductions off the 1:64 FP64
   pipe; Bucket 2 executes explicit non-contracted FP64 (``--fmad=false``) for
   0-bit CPU == GPU determinism at ``<= 0.5-1 ULP``.

.. _ozaki-diff:

How rgsafemath differs from standard Ozaki Scheme II
----------------------------------------------------

Layer 7 credits Ozaki, Uchino, and Imamura :cite:`ozakiOzakiSchemeIi2025`
for the core Residue Number System (RNS) matrix-multiplication framework:
power-of-two row/column scaling, quantization into signed ``int8`` residues modulo
pairwise-coprime moduli :math:`m_r \le 256`, batched INT8 GEMM, and Chinese
Remainder Theorem (CRT) reconstruction.

Standard floating-point Ozaki Scheme II implementations, however, perform CRT
accumulation and rounding (``rint``, ``ldexp``, ``fma``) in FP64 or double-double.
That creates two problems in practice:

1. **1:64 FP64 bottleneck returns inside CRT**: on Ada (L40S), Turing (TITAN RTX),
   and Blackwell consumer GPUs (RTX 5070), an FP64 CRT reconstruction loop
   stalls on the throttled FP64 pipe even though the batched INT8 GEMM itself
   ran at full tensor-core speed.

2. **Not bit-exact across architectures**: floating-point CRT accumulation,
   vendor-specific FMA contraction, and backend reduction order allow 1-ULP
   cross-architecture drift.

``rgsafemath`` Layer 7 introduces four algorithmic and systems extensions that
eliminate both problems:

.. table::

    +------------------------------+-----------------------------------------------------+--------------------------------------------------------------------------------------------+
    | Dimension                    | Standard Ozaki Scheme II (FP CRT)                   | ``rgsafemath`` (``Q16.112`` Layer 7)                                                       |
    +==============================+=====================================================+============================================================================================+
    | CRT inner ``r``-loop         | ``double`` / DD ``fma`` + ``rint`` (hits 1:64 FP64) | Pure ``INT32`` / ``INT64`` ``Q16.112`` + 39-bit Barrett (0 FP64, 0 ``%`` and ``/``)        |
    +------------------------------+-----------------------------------------------------+--------------------------------------------------------------------------------------------+
    | High-``s`` DD (``s=20..24``) | Risk of ``int64`` quantization overflow             | Exact IEEE-754 bit extraction + ``pow2_mod`` (zero overflow)                               |
    +------------------------------+-----------------------------------------------------+--------------------------------------------------------------------------------------------+
    | Cross-vendor parity          | Backend-dependent FP CRT rounding                   | 0-bit identical across 8 architectures & 3 vendors (CUDA/HIP/AMX/VNNI)                     |
    +------------------------------+-----------------------------------------------------+--------------------------------------------------------------------------------------------+
    | Norm scaling                 | :math:`L_\infty` or unguarded FP :math:`L_2`        | Overflow/underflow-free Cauchy-Schwarz :math:`L_2` (+8.59 bits, ``1e-315`` to ``1e200``)   |
    +------------------------------+-----------------------------------------------------+--------------------------------------------------------------------------------------------+
    | Kahan failure guards         | Omitted (silent NaN/spread failure)                 | Exact NaN/Inf fallback, 1-pass :math:`[C_\downarrow, C_\uparrow]`, hybrid Ozaki-I/II split |
    +------------------------------+-----------------------------------------------------+--------------------------------------------------------------------------------------------+
    | Library scope                | Standalone GEMM                                     | 1 of 7 layers (SIMD EFTs, ``ReproAcc``, < 1 ULP special fns, SIAM, Cholesky)               |
    +------------------------------+-----------------------------------------------------+--------------------------------------------------------------------------------------------+

****Why ``Q16.112`` is 0-bit identical everywhere.****
Inside the modulus loop :math:`r = 0, \dots, s - 1`, ``rgsafemath`` accumulates the
entire CRT sum in exact 128-bit signed fixed-point (``int64_t acc_hi``,
``uint64_t acc_lo``) using 39-bit Barrett reduction
``(int64 * B_r) >> 39`` and ``__umul64hi``.
Taking the exact fractional part modulo 1 is a single two's-complement sign
extension ``(acc_hi << 16) >> 16``, with zero FP64 instructions, zero integer
division/modulo, and zero ``rint`` calls inside the ``r``-loop; only ~5 FP64
operations execute at the very end to pack the normalized 128-bit integer back
to IEEE-754 ``double`` (or a 106-bit ``dd64`` pair at ``s = 24``).
Combined with deterministic IEEE-754 bit-extraction quantization and disabled FP
contraction (``--fmad=false`` / ``-ffp-contract=off``), every backend computes the
exact same bit pattern.

****Cauchy-Schwarz :math:`L_2` scaling and Kahan guards.****

- **Dynamic range recovery:** exponent-shifted ``uint64`` max/min tracking with
  bit-packed FP32 FMA accumulation recovers **+8.59 bits** of effective dynamic
  range and cuts error by **16.6x** at ``s = 12`` on localized Gaussian-process RBF
  matrices, while remaining exact on extreme scales (``1e200 * 1e-200`` ->
  ``1.55e-15`` rel. error; subnormal ``1e-315 * 1e305`` -> ``1.16e-15``).

- **Kahan failure-mode guards:** non-finite
  rows/columns (``NaN``, :math:`\pm\infty`) set ``kScaleNonFinite`` and route to an exact IEEE-754 fallback with zero overhead on finite rows; a single reconstruction pass supports directed rounding (``RN``, ``RD``, ``RU``, ``RZ``) and verified outward-rounded interval enclosures :math:`[C_\downarrow, C_\uparrow]` (4,096/4,096
  entries enclosed); and a 2-slice hybrid Ozaki-I + ``Q16.112`` Ozaki-II split
  defeats the 59-bit intra-row dynamic-range ("flea atop elephant") trap where
  single-scale modular GEMM suffers 100% relative error (``1.0 -> 0.0``).

.. _hardware-instructions:

Complete hardware instruction matrix (beyond MMA)
-------------------------------------------------

Every kernel family in ``rgsafemath``, the exact hardware instructions it
dispatches, and whether it bypasses the 1:64 FP64 pipe on AI/consumer GPUs:

.. table::

    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | Kernel / Stage                                                                                                                  | Hardware instructions used                                                                                                                                                                      | Bypasses 1:64 FP64?                                                                                                                                                                                                                | Implementation                                                                                                                      |
    +=================================================================================================================================+=================================================================================================================================================================================================+====================================================================================================================================================================================================================================+=====================================================================================================================================+
    | GPU INT8 GEMM                                                                                                                   | NVIDIA ``IMMA`` (``cublasGemmStridedBatchedEx``, ``8I->32I``); AMD CDNA2 ``MFMA`` (``hipblasGemmStridedBatchedEx``)                                                                             | **Yes** (22-28x L40S, 31-41x RTX 5070)                                                                                                                                                                                             | ``integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu``                                                                              |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | CPU INT8 / integer GEMM                                                                                                         | Intel AMX ``_tile_dpbssd``; AMD Zen 5 AVX-512 VNNI ``_mm512_dpbusd_epi32`` (+128 bias); Rust AVX-512F/AVX2 ``vpmuludq`` + ``vpaddq`` (6x21-bit primes)                                          | CPU (0-bit identical to GPUs)                                                                                                                                                                                                      | ``rgsafemath_amx_ozaki2.cc``, ``rgsafemath_vnni_ozaki2.cc``, ``crates/rgsafemath-core/src/ozaki.rs``                                |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | ``Q16.112`` CRT & Quantize                                                                                                      | Full-rate ``INT32`` / ``INT64`` ALU: ``__umul64hi`` (64-bit Barrett), ``(int64 * B_r) >> 39`` (Barrett39), ``__clzll``, bit shifts                                                              | **Yes** (0 FP64, 0 ``%`` and ``/`` in ``r``-loop; ~5 FP64 ops at final pack)                                                                                                                                                       | ``integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu``                                                                              |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | Cauchy-Schwarz :math:`L_2` scaling                                                                                              | ``uint64`` exponent bit-ops + full-rate FP32 ``__fmaf_rn`` (FP64 fallback only within ``5e-4`` of pow2 ``frexp`` boundary or subnormals)                                                        | **Yes** (common path)                                                                                                                                                                                                              | ``integrations/gpu_ozaki/rgsafemath_ozaki2_v2_gpu.cu``                                                                              |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | ``ReproAcc`` reductions (``repro_sum``, ``repro_dot``, PCG, MPI/UCX)                                                            | 67-limb radix-:math:`2^{32}` ``int64`` superaccumulator + GPU shared-mem ``atomicAdd``; CPU AVX-512F/AVX2 ``vpsllvq``, ``vpsrlvq``, ``vpaddq``                                                  | **Yes** for ``repro_sum`` (0 FP64). Ordinary ``repro_dot`` pairs use one ``two_prod``; underflow and overflow cancellation use the exact base-2^-2148 fallback, then one rounding. That fallback is not the ``repro_sum`` contract | ``rgsafemath_ozaki2_gpu.cu``, ``crates/rgsafemath-core/src/repro.rs``                                                               |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | GPU-resident blocked Cholesky (``gpridge`` ``1/r`` GP)                                                                          | Trailing SYRK & panel TRSM on INT8 MMA + fused lower-triangle ``Q16.112`` CRT; 64x64 diagonal panels on explicit ``__dadd_rn``, ``__ddiv_rn``, ``__dsqrt_rn`` + ``__shfl_down_sync`` warp trees | **Yes** on :math:`O(N^3)` bulk (3.17-3.53x end-to-end on RTX 5070)                                                                                                                                                                 | ``integrations/gpridge/rgsafemath_gpr_cholesky_bench.cu``                                                                           |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+
    | Special & elementary (``erfcx``, ``exp``, ``ln``, ``lambert_w``, ``phi1/2``, ``sinpi/cospi``), ``sum2`` / ``dot2``, ``siam.rs`` | Explicit non-contracted FP64 (``--fmad=false`` / ``-ffp-contract=off``, ``__dadd_rn``, ``__dmul_rn``, ``__fma_rn``); CPU AVX-512F, AVX2+FMA, NEON, Google Highway (SSE4..SVE2/RVV)              | **No** (goal: 0-bit CPU == GPU determinism & < 0.5-1 ULP, not FP32/INT emulation)                                                                                                                                                  | ``rgsafemath_ozaki2_gpu.cu``, ``integrations/highway/rgsafemath_highway.cc``, ``crates/rgsafemath-core/src/{special,elem,siam}.rs`` |
    +---------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------+

****Could vector special functions also bypass 1:64 FP64 on L40S?****
In principle, yes: evaluating reduced-domain polynomials with FP32-pair
(float-float / Dekker-on-FP32) arithmetic or 64-bit fixed-point integer horner
chains avoids the 1:64 FP64 pipe.
The trade-off is precision: FP32-pair gives roughly 48 bits of mantissa rather
than full 53-bit ``<= 0.5 ULP`` binary64 certification.
Because scientific special-function workloads (tunneling rates, GP marginal
likelihoods, exponential integrators) are typically memory- or GEMM-dominated
while sensitive to derivative smoothness and tail ULP accuracy, ``rgsafemath``
keeps special functions on certified non-contracted FP64 today and reserves
integer emulation for ``O(N^3)`` matrix algebra and ``ReproAcc`` reductions.

.. _cross-vendor-parity:

Verified 8-architecture, 3-vendor 0-bit parity
----------------------------------------------

The rates, speedups, and FNV-1a digests below are the v0.5.1 multi-vendor audit.
They are recorded here as that measurement, not relabeled as a later release.

Across all **17 verified GEMM and double-double configurations**
(:math:`N \in \{1024, 2048, 4096, 8192\}`, :math:`s \in \{10, 12, 14, 16\}`, plus
:math:`N = 1024, s = 24` double-double), all eight architectures spanning NVIDIA,
AMD, and Intel silicon reproduce the **exact same** 64-bit FNV-1a digest over
every output IEEE-754 bit pattern:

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

**End-to-end solver proof (GPU-resident Gaussian-process Cholesky).**
On the exact inverse-distance (``1/r``) joint energy-force Gaussian-process
covariance matrix (``SexpatCF``, 4-atom 12D system, ``N = 8,192``, block size
``b = 256``), GPU-resident ``Q16.112`` blocked Cholesky runs in **146.31 ms** at
``s = 14`` (**3.17x** faster than cuSOLVER FP64 ``dpotrf`` at 464.28 ms) and
**131.60 ms** at ``s = 12`` (**3.53x**) on RTX 5070, and **96.75 ms** on A100, with
negative log marginal likelihood relative difference ``1.95e-9`` (``s = 14``) and
0-bit identical :math:`L` and :math:`\alpha` outputs across Blackwell and Ampere.
On ill-conditioned SPD Gram matrices (:math:`\kappa = 10^2 \text{--} 10^{12}`), FP32
loses positive-definiteness at :math:`\kappa \ge 10^8`, whereas ``Q16.112`` at
``s = 24`` improves Cholesky accuracy by **17x--170x** over native FP64.

.. _kahan-siam:

Kahan and SIAM scalar numerical safety (``siam.rs``)
----------------------------------------------------

Alongside matrix and reduction kernels,
``rgsafemath_core::siam`` (exposed through Rust and the C11 ABI) provides zero-dependency ``no_std``
defenses against classical floating-point traps audited against 256-bit GNU
MPFR:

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

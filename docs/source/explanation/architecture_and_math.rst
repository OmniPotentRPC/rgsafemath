=========================================
Architecture and mathematical foundations
=========================================


``rgsafemath`` unifies seven layers of certified IEEE-754 numerical primitives
from one zero-dependency ``no_std + alloc`` Rust core.
For the full comparison against standard floating-point Ozaki Scheme II and the
hardware instruction matrix across CPUs and 1:64-FP64 GPUs, see :doc:`ozaki_and_hardware`.

Layer 1: Error-free transformations and SIMD reduction
------------------------------------------------------

Knuth's ``TwoSum`` and Dekker's ``TwoProd`` :cite:`dekkerFloatingpointTechniqueExtending1971`
decompose elementary operations into an exact sum of two floating-point numbers.
Following Ogita, Rump, and Oishi :cite:`ogitaAccurateSumDot2005` and
Rump :cite:`rumpUltimatelyFastAccurate2009`, ``sum2`` and ``dot2`` maintain
dual SIMD accumulator lanes (16 parallel ``f64`` lanes under AVX-512F, 8 under
AVX2+FMA, plus single-source Google Highway across SSE4 through SVE2/RVV) and
merge them via exact ``Sum2::merge``, hiding instruction latency so 106-bit
compensated reductions outperform scalar uncompensated loops by 3--4x.

For software FMA without hardware support, ``exact_fma_ro`` implements the
Boldo--Melquiond round-to-odd algorithm :cite:`boldoEmulationFmaCorrectly2008`.
Neumaier summation :cite:`neumaierRundungsfehleranalyseEinigerVerfahren1974`
and arbitrary-order ``sum_k`` / ``dot_k`` cover streaming and extreme condition
numbers (:math:`\kappa > 10^{30}`).

Layer 2: CPU Ozaki Scheme II CRT matrix multiplication
------------------------------------------------------

Building on error-free matrix splitting :cite:`ozakiErrorfreeTransformationsMatrix2012`
and Ozaki Scheme II :cite:`ozakiOzakiSchemeIi2025`, ``ozaki2_gemm`` scales
rows and columns by exact powers of two (eliminating division rounding error),
transposes the right operand into a flat contiguous panel, accumulates products
in AVX-512F 4x16 / AVX2 4x8 ``vpmuludq`` microkernels over six 21-bit primes with
zero inner-loop divisions, and reconstructs the signed integer inner product via
the Chinese Remainder Theorem with outward-rounded entrywise forward-error
certificates following Higham's error-analysis framework :cite:`highamAccuracyStabilityNumerical2002`.

Layer 3: Sollya and AAA-Mobius elementary & special kernels
-----------------------------------------------------------

``ln_reduced`` evaluates a 32-panel degree-8 Sollya minimax polynomial on :math:`[1, 2]` with exact IEEE-754 bit constants; ``ln_certified``
combines binary exponent splitting with Sterbenz-exact ``ln1p_small`` near
:math:`x = 1` to eliminate cancellation across the entire positive binary64 domain,
including subnormals.
The special-function layer
(``rgsafemath_core::special``) extends this to single-branch pole-free Mobius (11,11) ``erfcx_certified``
(guided by AAA rational approximation :cite:`nakatsukasaAaaAlgorithmRational2018`,
0.5074 ULP on :math:`[0, 10^{150}]`), subnormal-exact
``erfc_certified`` and ``erf_certified``, Puiseux-EFT ``lambert_w0_certified`` /
``lambert_wm1_certified`` :cite:`corlessLambertWFunction1996`,
Kassam--Trefethen ``phi1`` / ``phi2`` :cite:`kassamFourthOrderTimeStepping2005`,
IEEE 754-2019 ``sinpi`` / ``cospi``, and Blanchard--Higham--Higham ``log_add_exp`` /
``log_sum_exp`` :cite:`blanchardAccuratelyComputingLogSumExp2021`.

Layer 4: Exact dyadic-rational oracle and interval enclosures
-------------------------------------------------------------

Every kernel is property-tested against ``exact_sum_f64`` and ``exact_dot_f64``, an
internal zero-dependency arbitrary-precision dyadic-rational accumulator
inspired by exact summation algorithms :cite:`zhuCorrectRoundingHybrid2009`,
alongside directed-rounding ``Interval`` and ``ErrorClass`` error budgets.
Finite ``Interval`` ``+``, ``-``, ``\*``, ``div_scalar``, and dependency-aware ``square``
each move an endpoint by at most 1 ULP, outward.
AVX-512F embedded rounding is used only when that target is compiled in and the
``portable`` feature is off.
Every other build, including ``no_std``, uses the portable residual path.

Layer 5: Rank-invariant ReproAcc, half precision, and HPC/ML bindings
---------------------------------------------------------------------

``ReproAcc`` is a 552-byte ``no_std``, ``#[repr(C)]`` signed radix-:math:`2^{32}`
superaccumulator (``67`` ``i64`` limbs covering exponents :math:`[-1074, 1023]`) with
associative, commutative ``.merge()`` and exact round-to-nearest-even
``.finalize()``.
It guarantees 0-bit identical reductions across OpenMP/Rayon threads, MPI ranks
(including zero-code-change ``LD_PRELOAD`` PMPI interposition), direct UCX UCP tag
and Active-Message collectives, Cap'n Proto ``ReproAccFrame`` RPC, PyTorch
``torch.compile``, and JAX XLA FFI, alongside exhaustively verified ``f16`` / ``bf16``
reductions and zero-heap ``Eigen<dd64>`` / ``Eigen<Interval>`` custom scalars.

``repro_sum`` is reproducible finite summation: one nearest-even rounding of the exact sum, with canonical quiet NaN ``0x7ff8_0000_0000_0000``.
``repro_dot`` is a different contract.
Ordinary products use one ``two_prod`` and then ``ReproAcc``.
Products that underflow or overflow that product use a lazy exact base-2^-2148
accumulator before the same single rounding.
On AVX-512F hosts,
``ReproAcc::add_slice`` runs an adaptive 2-limb signed-mantissa vector pass for same-limb streams and hands off mixed-exponent streams (``std``, >= 2048 remaining values) to a 4096-bucket pass aimed at parity with Neal's ``xsum_large``.
The Snakemake Slurm receipt ``benchmarks/results/xsum_parity_9950x.json``
(2026-12-18, Ryzen 9 9950X, ``N = 1000000``, one thread, best of 15, job 49952)
has
``bit_exact`` true on all five distributions, and the fast path beats both ``xsum_large``
and ``xsum_small``.
Versus
``xsum_large``: ``uniform_0_1`` 0.1123 ms vs 0.9064 ms (8.07x), ``narrow_signed``
0.1137 ms vs 0.6091 ms (5.36x),
``wide_mixed_exp_500`` 0.4333 ms vs 0.4357 ms, ``wide_mixed_exp_1000`` 0.4496 ms vs
0.4550 ms, and ``adversarial_cancel`` 0.4921 ms vs 0.4983 ms.
The matching ``xsum_small`` times are 1.2144 ms, 1.1987 ms, 1.3922 ms, 1.3721 ms,
and 1.5239 ms (3.05x-10.81x).
Opt-in ``OrderedF64`` keeps logical-order tree state in the RGO1 wire.
It is not the default reduction, and it is not ``repro_sum``.

Layer 6: Kahan and SIAM scalar numerical safety (``siam.rs``)
-------------------------------------------------------------

``rgsafemath_core::siam`` eliminates textbook scalar cancellation, overflow, and loss-of-orthogonality failures: ``solve_quadratic_real``, ``kahan_triangle_area``, ``angle_rad``,
``acute_angle_rad``, ``subspace_angles_rad``, ``welford_stats`` / ``chan_merge``,
``comp_horner``, ``log1mexp``, ``blue_norm2``,
``ruiz_equilibrate``, ``robust_complex_div``, ``safe_givens``, and two-pass modified
Gram--Schmidt (``mgs2_reorthogonalize``), all audited against 256-bit GNU MPFR.

Layer 7: Multi-vendor Q16.112 fixed-point Barrett CRT GEMM & GPU Cholesky
-------------------------------------------------------------------------

For GPU tensor cores (NVIDIA CUDA ``IMMA``, AMD CDNA2 HIP ``MFMA``) and CPU INT8
matrix engines (Intel Xeon Emerald Rapids AMX ``_tile_dpbssd``, AMD Zen 5 AVX-512
VNNI
``_mm512_dpbusd_epi32``), Layer 7 replaces floating-point CRT loops with a zero-FP64-loop 128-bit ``Q16.112`` fixed-point 39-bit Barrett CRT, overflow/underflow-free Cauchy-Schwarz :math:`L_2`
norm scaling, and Kahan NaN / directed-rounding / hybrid Ozaki-I/II guards.
All eight verified architectures produce identical 64-bit FNV-1a bit digests
across 17 GEMM and 106-bit double-double (``s = 24``) configurations, and the same
engine lowers GPU-resident blocked Cholesky for inverse-distance (``1/r``)
Gaussian-process covariance matrices (``3.17x--3.53x`` over cuSOLVER FP64 on RTX
5070).
See :doc:`ozaki_and_hardware` for complete instruction-level details and
verified tables.

Exact products, logical order, and goal certificates
----------------------------------------------------

``gemm_exact_residual`` returns the nearest-even value of exact ``C - A B``.
The direct engine defers radix-2^64 carries.
The sparse panel contracts only the supported entries.
``Auto`` picks the cheaper engine.
``exact_gemm`` rounds that exact product once.
``bounded_limbs`` (direct), ``sparse_panel``, ``output_lattice_crt``, and
``output_lattice_sparse_low_byte`` agree on those bits, as does ``auto``.
``centered_crt_gemm_i64`` returns the exact integer instead.
Its six center modes change the proved radius, not the integer.
MPI reduces packed output-lattice residues with a commutative ``MPI_Op``.
The root rounds only after that reduction.
``goal_cert_gp_posterior`` turns a coarse SPD preconditioner, for example an
Ozaki-II Cholesky factor, into a sharp Loewner posterior interval.
The residual is ``gemm_exact_residual`` and the grams are ``repro_dot``.
``goal_cert_pcg_refine`` runs PCG only on columns that still miss ``(tau_mu, tau_var)``.

Runtime topology and bit-exact dispatch
---------------------------------------

``HardwareTopology::detect`` is a process-wide probe.
It loads libhwloc with dlopen and reads object counts through
hwloc\_get\_type\_depth and hwloc\_get\_nbobjs\_by\_depth.
Cache sizes come from sysfs, so the probe does not depend on the ``hwloc_obj``
layout.
If hwloc is absent, the same snapshot is filled from sysfs and
``available_parallelism``.
If that tree is unreadable, ``compile_time_default`` supplies a one-core portable
topology.
``runtime_cpu_profile`` then selects the Zen 5 AVX-512, AVX2, NEON, or portable
tile profile from the detected ISA, not from the compiler ``-C target-cpu``.

``ExactGemmSelect::Auto`` calls ``output_lattice_exact_gemm``.
With ``std``, that plans the product and asks the process-wide
``BayesianDispatcher`` (``DispatchPolicy::BayesianLcb``) for an arm.
The context is
``[1, ln(1+mnk), ln(1+active), ln(1+bit width), ln(1+channels), ln(1+bytes/L2)]``,
and L2 comes from ``HardwareTopology``.
The arms are ``BoundedLimb``, ``SparsePanel``, ``OutputLatticeCrt``, and
``OutputLatticeLowByte``.
CRT and low-byte arms are eligible only when the plan has a positive odd-lattice
channel count.
The reward is ``ln(elapsed_ns)``.
Each arm keeps a 6-coefficient Gaussian posterior and applies one rank-1
Sherman-Morrison update, with no heap traffic.
A dominance guard drops an arm whose posterior mean is worse than the best mean
by more than ``ln(1.8)``.
``no_std`` builds skip the bandit and use ``OutputLatticePlan::recommended_backend``.
Every arm rounds the exact product once, to nearest even, so a different arm
does not change a single output bit.
C11: ``rgsafemath_hardware_topology`` (``source`` 0 compile time, 1 sysfs, 2 hwloc;
``simd_flags`` bit0 avx512f, bit1 avx512vnni, bit2 avx2, bit3 fma, bit4 neon), ``rgsafemath_dispatcher_reset``, and ``rgsafemath_dispatcher_set_policy``
(0 analytical, 1 Bayesian LCB, 2 Thompson with seed ``0x5A17C0DE``).
Python: ``hardware_topology``, ``dispatcher_stats``,
``dispatcher_reset``, and ``dispatcher_set_policy`` (``analytical`` or ``analytical_only``,
``bayesian_lcb`` or ``lcb``, ``thompson``; ``beta`` defaults to 0.25).
``benchmarks/results/exact_gemm_9950x.json`` is the Ryzen 9 9950X receipt
(``bit_exact`` true on every engine).
``dense96x768x96``:
``bounded_limbs`` 7.5572 ms, ``gemm_exact_residual`` 7.9885 ms, ``auto`` 8.0882 ms, ``sparse_panel``
10.2825 ms, ``output_lattice_crt`` 11.6732 ms.
``half_dense96x768x96``: ``sparse_panel`` 3.7947 ms, ``gemm_exact_residual`` 4.1515
ms, ``auto`` 4.9352 ms, ``output_lattice_crt`` 9.6654 ms, ``bounded_limbs`` 29.4790
ms.
``sparse_lu_panel96``: ``auto`` 0.2175 ms is fastest, then
``sparse_panel`` 0.2332 ms, ``gemm_exact_residual`` 0.2662 ms, ``bounded_limbs``
0.7812 ms, ``output_lattice_crt`` 5.3951 ms.

GPU NVRTC specialization
------------------------

``integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp`` (``rgsm::nvrtc_jit``)
JIT-specializes three kernels through NVRTC: Q16.112 panel quantize, the Q16.112
CRT epilogue, and the 67-limb ReproAcc row sum.
Block size, items per thread, and the accumulation stage are baked into PTX
immediates.
``NvrtcJit`` caches the PTX in a process map and on disk under
``$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx`` (or ``/tmp/rgsafemath_nvrtc_cache``).
``FetchMode::PreferCache`` reuses either cache; ``ForceNvrtc`` compiles again.
``GpuBayesianBandit`` picks the launch shape online.
It has 18 arms: block sizes 128, 256, and 512, items per thread 4, 8, and 16,
and stage strategy 0 or 1.
The context is ``[1, ln(1+rows), ln(1+width), ln(1+rows*width)]``.
The reward is ``ln(elapsed_ms * 1e6)``.
``select`` is linear lower confidence bound with ``beta = 1``.
An arm that has not been pulled scores LCB ``-1e300``, so the first pass tries
every arm once.
Host-side tables and the bandit still compile when ``RGSM_NVRTC_JIT_NO_CUDA`` is
set; loading PTX needs ``libnvrtc`` and the CUDA driver.
``benchmarks/results/gpu_nvrtc_cub_rtx5070.json`` is the RTX 5070 (``sm_120``, CUDA
runtime 13.4, FMAD off) receipt.
Warm JIT quantize is 1.83x-1.89x faster than AOT at ``s = 8, 10, 12, 14``
(``jit_quantize_ms`` 0.0396800004, 0.0500160009, 0.0566719994, 0.067776002 versus
``aot_quantize_ms`` 0.0733439997, 0.0916799977, 0.107136004, 0.128000006), and the
CRT epilogue is 1.09x-1.16x faster, with 0 mismatches.
GPU bandit ``speedup_vs_default`` is 1.87161725, 2.67281104, and 3.49229811 on
``(rows, width)`` ``(1, 1000000)``, ``(256, 4096)``, and ``(4096, 256)``.
NVIDIA CCCL/CUB ``cub::DeviceReduce::Sum`` with
``cuda::execution::determinism::gpu_to_gpu`` returns ``0x0000000000000000`` and
``cub_max_abs_err`` ``1e+16`` on adversarial cancellation at ``n = 100000``,
``1000000``, and ``10000000``.
GPU ``ReproAcc`` stays at 0 ULP and is order-invariant on forward, reversed, and
permuted inputs.

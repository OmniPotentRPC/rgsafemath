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
The Snakemake Slurm receipt ``benchmarks/results/xsum_parity_9950x.json`` records
bit-identical parity with ``xsum_large`` on a Ryzen 9 9950X (0.112 ms to 0.492 ms
versus 0.436 ms to 0.906 ms).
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

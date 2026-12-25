=========================================
Architecture and mathematical foundations
=========================================


``rgsafemath`` unifies seven layers of certified IEEE-754 numerical primitives.
All layers build on one zero-dependency ``no_std + alloc`` Rust core.
See :doc:`ozaki_and_hardware` for Ozaki-II and hardware details.
That page covers CPU/GPU instruction matrices and 1:64-FP64 GPU comparisons.

Layer 1: Error-free transformations and SIMD reduction
------------------------------------------------------

Knuth's ``TwoSum`` and Dekker's ``TwoProd`` split ops into two exact floats.
The EFT basis follows :cite:`dekkerFloatingpointTechniqueExtending1971`.
``sum2`` and ``dot2`` follow :cite:`ogitaAccurateSumDot2005`.
They also build on Rump :cite:`rumpUltimatelyFastAccurate2009`.
Dual SIMD accumulators run 16 ``f64`` lanes on AVX-512F and 8 on AVX2+FMA.
One Google Highway source covers SSE2 to AVX-512, NEON and SVE.
Lanes merge via exact ``Sum2::merge``, hiding instruction latency.
An infinite term or an overflow gives the infinity of plain arithmetic.
106-bit compensated reductions beat scalar uncompensated loops by 3--4x.

Without hardware FMA, ``exact_fma_ro`` uses Boldo--Melquiond round-to-odd.
See :cite:`boldoEmulationFmaCorrectly2008` for that algorithm.
Neumaier summation handles streaming cancellation.
See :cite:`neumaierRundungsfehleranalyseEinigerVerfahren1974`.
Arbitrary-order ``sum_k`` and ``dot_k`` handle :math:`\kappa > 10^{30}`.

Layer 2: CPU Ozaki Scheme II CRT matrix multiplication
------------------------------------------------------

``ozaki2_gemm`` builds on error-free splitting and Ozaki Scheme II.
See :cite:`ozakiErrorfreeTransformationsMatrix2012`.
See also :cite:`ozakiOzakiSchemeIi2025` for the RNS formulation.
Rows and columns scale by exact powers of two with zero division rounding.
The right operand transposes into a flat contiguous panel.
AVX-512F 4x16 and AVX2 4x8 ``vpmuludq`` microkernels use six 21-bit primes.
The inner loop executes zero integer divisions.
CRT reconstruction yields signed integer inner products.
Outward-rounded entrywise forward-error certificates follow Higham.
See :cite:`highamAccuracyStabilityNumerical2002` for the framework.

Layer 3: Sollya and AAA-Mobius elementary & special kernels
-----------------------------------------------------------

Each kernel evaluates its result as an unevaluated sum of two numbers.
It rounds that sum once, so the error stays close to half an ULP.
All coefficients and table entries are exact IEEE-754 bit constants.
The logarithm and the exponential read tables, as Tang proposed.
See :cite:`tangTabledrivenImplementationLogarithm1990` for the
logarithm.
See :cite:`tangTabledrivenImplementationExponential1989` for the
exponential.

``ln_certified`` splits off the exponent and looks up a reciprocal in 128 entries.
The product with that reciprocal, less 1, is exact and at most :math:`2^{-7}`.
A short series of it is added to the logarithm of the table entry.
``ln1p_certified`` holds :math:`1 + t` as an exact sum, so nothing cancels near 0.
``log1mexp``, ``log_sinh_positive``, ``log_add_exp`` and Lambert W use the same core.
The domain is every positive binary64 number, subnormal ones included.
``log2_certified`` and ``log10_certified`` read the same table.
They multiply the logarithm of the significand by a constant in double-double.
The exponent is added last, so a power of the base has its exact logarithm.

The special-function module is ``rgsafemath_core::special``.
``erfcx_certified`` uses a single-branch pole-free Mobius (11,11) form.
AAA guides it :cite:`nakatsukasaAaaAlgorithmRational2018`.
The largest error found on :math:`[-26.6, 10^{150}]` is 0.5098 ULP.
See :doc:`../reference/kernels` for the other kernels.
It also provides subnormal-exact ``erfc_certified`` and ``erf_certified``.
Puiseux-EFT powers ``lambert_w0_certified`` and ``lambert_wm1_certified``.
See :cite:`corlessLambertWFunction1996` for Lambert W branches.
Kassam--Trefethen ``phi1`` and ``phi2`` follow the contour-integral design.
See :cite:`kassamFourthOrderTimeStepping2005`.
IEEE 754-2019 ``sinpi`` and ``cospi`` have exact integer zeros.
``log_add_exp`` and ``log_sum_exp`` follow Blanchard--Higham--Higham.
See :cite:`blanchardAccuratelyComputingLogSumExp2021`.

The module ``rgsafemath_core::statistics`` has the functions behind error bars.
``ln_gamma_certified`` steps to an argument within 1/2 of 2.
There it uses the power series about 2, with both zeros as exact factors.
From 8 on it uses Stirling's series.
At these zeros, two other common methods subtract terms of the size of 1.
One is the formula of Lanczos :cite:`lanczosPrecisionApproximationGamma1964`.
The other is Stirling's series after an upward shift :cite:`hareComputingPrincipalBranch1997`.
The probabilities of the normal distribution run the kernels of ``erf`` and
``erfcx`` on the exact :math:`x^2/2`.
The quantile starts from the algorithm AS 241 :cite:`wichuraAlgorithm241Percentage1988`.
One Newton step with a residual in double-double follows.

``ln_beta_certified`` cancels the large parts of its three logarithms by hand,
like Algorithm 708 :cite:`didonatoAlgorithm708Significant1992`.
``beta_inc_certified`` returns both tails of the incomplete beta function.
It computes the tail away from the mean, so a small tail keeps its digits.
For small parameters that is a power series.
For the others it is an integral over the logarithm of the odds.
A Gauss-Legendre rule with 36 nodes serves every pair of parameters, because the
integrand is analytic :cite:`trefethenGaussQuadratureBetter2008`.
The Student t distribution runs the same code.
Its quantile starts from Algorithm 396 :cite:`hillAlgorithm396Students1970`.
Newton steps for the logarithm of t follow.

``beta_quantile_certified`` inverts ``beta_inc_certified`` and returns x and 1 - x.
It is Newton's method for the logarithm of the odds.
The density gives two more terms of each step.
The logarithm of either tail is a concave function of the logarithm of the odds,
so the iteration converges from every start value.
The first value is the expansion of Carter :cite:`carterApproximationPercentagePoints1947`.
The algorithm AS 109 starts from it too :cite:`cranRemarkAlgorithms1977`.
For small parameters and far tails the power series gives the first value.

``gamma_inc_certified`` returns both tails of the incomplete gamma function.
This function is the limit of ``beta_inc`` for a growing second parameter.
The same series serve it, and the same quadrature over the logarithm of x.
The gamma, chi-squared and Poisson distributions take their tails from it.

Layer 4: Exact dyadic-rational oracle and interval enclosures
-------------------------------------------------------------

Every kernel is property-tested against ``exact_sum_f64`` and ``exact_dot_f64``.
That oracle is a zero-dependency arbitrary-precision dyadic accumulator.
It follows exact summation work :cite:`zhuCorrectRoundingHybrid2009`.
Directed-rounding ``Interval`` and ``ErrorClass`` track formal error budgets.
Finite ``Interval`` ops cover ``+``, ``-``, ``\*``, ``div_scalar``, and ``square``.
Dependency-aware ``square`` and each binary op move endpoints <= 1 ULP outward.
AVX-512F embedded rounding is used when compiled in with ``portable`` off.
Every other build, including ``no_std``, uses the portable residual path.

Layer 5: Rank-invariant ReproAcc, half precision, and HPC/ML bindings
---------------------------------------------------------------------

``ReproAcc`` is a 552-byte ``no_std``, ``#[repr(C)]`` signed superaccumulator.
It uses ``67`` radix-:math:`2^{32}` ``i64`` limbs.
Bit 0 has weight ``2^-1074`` and bit 2143 has weight ``2^1069``.
``.merge()`` is associative and commutative; ``.finalize()`` rounds nearest-even.
Reductions are 0-bit identical across OpenMP/Rayon threads and MPI ranks.
This includes zero-code-change ``LD_PRELOAD`` PMPI interposition.
It also covers direct UCX UCP tag and Active-Message collectives.
RPC and ML bindings span Cap'n Proto ``ReproAccFrame``, PyTorch, and JAX.
PyTorch uses ``torch.compile`` and JAX uses native XLA FFI.
The layer also ships exhaustively verified ``f16`` and ``bf16`` reductions.
Zero-heap ``Eigen<dd64>`` and ``Eigen<Interval>`` provide custom C++ scalars.

``repro_sum`` performs reproducible finite summation with one rounding.
It rounds the exact sum once to nearest-even.
Canonical quiet NaN is ``0x7ff8_0000_0000_0000``.
``repro_dot`` rounds the exact dot once, to nearest even.
It is not the 552-byte ``repro_sum`` partition.
Ordinary products use one ``two_prod_fma`` and then ``ReproAcc`` (hardware FMA under
``std``, Veltkamp-Dekker ``two_prod`` under ``no_std``).
Finite products outside ``[54, 2046]`` use a lazy exact base-2^-2148 accumulator.
The band includes subnormals, underflow, overflow, and cancellation.
Under ``no_std`` the fast band is tighter.
Both paths end with the same single nearest-even rounding.
Any NaN is the canonical quiet NaN.
On AVX-512F hosts, ``ReproAcc::add_slice`` runs an adaptive 2-limb vector pass.
That fast path handles same-limb streams with signed-mantissa lanes.
Mixed-exponent streams (``std``, >= 2048 values left) hand off to 4096 buckets.
That bucket pass targets parity with Neal's ``xsum_large``.
Receipt ``benchmarks/results/xsum_parity_9950x.json`` records the 2026-12-18 run.
Host: Ryzen 9 9950X, ``N = 1000000``, one thread, best of 15, Slurm job 49952.
All five distributions report ``bit_exact`` true.
The fast path beats both ``xsum_large`` and ``xsum_small`` on every distribution.
Versus ``xsum_large``: ``uniform_0_1`` 0.1123 ms vs 0.9064 ms (8.07x).
``narrow_signed`` is 0.1137 ms vs 0.6091 ms (5.36x).
``wide_mixed_exp_500`` is 0.4333 ms vs 0.4357 ms.
``wide_mixed_exp_1000`` is 0.4496 ms vs 0.4550 ms.
``adversarial_cancel`` is 0.4921 ms vs 0.4983 ms.
Matching ``xsum_small`` times are 1.2144, 1.1987, 1.3922, 1.3721, and 1.5239 ms.
That yields a 3.05x-10.81x speedup over ``xsum_small``.
Opt-in ``OrderedF64`` keeps logical-order tree state in the RGO1 wire.
It is not the default reduction, and it is not ``repro_sum``.

Layer 6: Kahan and SIAM scalar numerical safety (``siam.rs``)
-------------------------------------------------------------

``rgsafemath_core::siam`` prevents textbook scalar cancellation and overflow.
It also prevents loss of orthogonality across vectors and matrices.
Scalar helpers: ``solve_quadratic_real``, ``kahan_triangle_area``, ``log1mexp``.
Angles: ``angle_rad``, ``acute_angle_rad``, and ``subspace_angles_rad``.
Statistics and polynomials: ``welford_stats``, ``chan_merge``, ``comp_horner``.
Norms and scaling: ``blue_norm2``, ``ruiz_equilibrate``, ``robust_complex_div``.
Orthogonalization uses ``safe_givens`` and two-pass ``mgs2_reorthogonalize``.
Every primitive is audited against 256-bit GNU MPFR.

Layer 7: Multi-vendor Q16.112 fixed-point Barrett CRT GEMM & GPU Cholesky
-------------------------------------------------------------------------

Layer 7 targets GPU tensor cores (NVIDIA CUDA ``IMMA``, AMD CDNA2 HIP ``MFMA``).
It also targets CPU INT8 engines: Intel Xeon Emerald Rapids AMX ``_tile_dpbssd``.
On AMD Zen 5, it dispatches AVX-512 VNNI ``_mm512_dpbusd_epi32``.
It replaces FP CRT loops with a zero-FP64-loop 128-bit ``Q16.112`` Barrett CRT.
Scaling uses overflow/underflow-free Cauchy-Schwarz :math:`L_2` norms.
Kahan guards cover NaN, directed rounding, and hybrid Ozaki-I/II splits.
All eight verified architectures yield identical 64-bit FNV-1a bit digests.
Parity holds across 17 GEMM and 106-bit double-double (``s = 24``) configs.
The same engine lowers GPU-resident blocked Cholesky for ``1/r`` GP matrices.
At ``N = 8192`` on RTX 5070 (v0.7.0 e2e), Q16.112 ``s = 14`` runs in 167.360 ms.
That is 2.76x faster than cuSOLVER FP64 at 461.251 ms.
The older factor-only figure on that matrix was 3.17x--3.53x.
See :doc:`ozaki_and_hardware` for instruction details and tables.

Exact products, logical order, and goal certificates
----------------------------------------------------

``gemm_exact_residual`` returns the nearest-even value of exact ``C - A B``.
``exact_gemm`` rounds the exact product ``A B`` once, to nearest even.
``bounded_limbs``, ``sparse_panel``, ``output_lattice_crt``, and
``output_lattice_sparse_low_byte`` agree on those bits, as does ``auto``.
``centered_crt_gemm_i64`` returns the exact integer instead.
Its six center modes change the proved radius, not the integer.
MPI reduces packed output-lattice residues with a commutative ``MPI_Op``.
The root rounds only after that reduction.
``goal_cert_gp_posterior`` turns a coarse SPD preconditioner into intervals.
An Ozaki-II Cholesky factor is one allowed preconditioner.
The intervals are outward-rounded Loewner bounds on mean and variance.
The residual is ``gemm_exact_residual`` and the grams are ``repro_dot``.
``goal_cert_pcg_refine`` runs PCG only on columns past ``(tau_mu, tau_var)``.

Cholesky factor
---------------

``SpdFactor`` factors a symmetric positive definite matrix, with a shift of its
diagonal if one is given.
It forms the columns from left to right.
See :cite:`highamAccuracyStabilityNumerical2002` for the algorithm.
Every inner product is a compensated one, in the factor and in the solutions.
So the product of the factor and its transpose differs from the matrix by at
most 4 units of roundoff per entry, relative to the diagonal, for every order up
to 2^25.
A pivot that is not positive is an error with its column and its value.
No entry is ever replaced.
The condition number is estimated from a few solutions.
See :cite:`highamFortranCodesEstimating1988` for that method.

A factorization that completes is no proof that every eigenvalue is positive.
``proves_positive_definite`` gives the proof.
It factors the matrix after its diagonal was lowered by a bound for all rounding
errors.
See :cite:`rumpVerificationPositiveDefiniteness2006` for the theorem.

How the exact products are added
--------------------------------

An exact sum of products fits in a wide enough integer.
Malcolm chose the accumulator for each number by its exponent.
See :cite:`malcolmAccurateFloatingpointSummation1971`.
Demmel and Hida bounded how many numbers such accumulators can take.
See :cite:`demmelAccurateEfficientFloating2004`.
Neal lets the carries wait over many additions.
See :cite:`nealFastExactSummation2015`.
``gemm_exact_residual`` does this for all outputs of a matrix product.

A scan first reads the exponents and the trailing zeros of both operands.
It keeps them for each column of ``A`` and for each row of ``B``.
They give a power of two that divides every product.
They also give the number of bits that the sums need.

- Up to 126 bits, every entry becomes a 64-bit integer.
  Its unit is one power of two for its column of ``A`` or its row of ``B``.
  An entry that is too long for 64 bits passes its shift to the other factor.
  A product is then one integer multiplication.
  The products of an output add up in 128 bits.

- Wider sums use a fixed grid of 64-bit words.
  It reaches from :math:`2^{-2150}` to :math:`2^{2138}` and holds every binary64
  product.
  An output with many products has one sum for every eighth bit.
  An output with few products has one sum for every word.
  The carries run once, when all products of the output are in.

The dense engine takes a dot product for every output.
The packed engine keeps only the nonzero entries.
It adds the products of an entry of ``A`` and a row of ``B`` to the outputs of a
row.
``Auto`` computes the expected time of both engines and takes the faster one.
Those times follow from the numbers of outputs, products, and nonzero entries.
``SparseOuter`` is the packed engine.
``DeferredDense`` is the dense engine.
It leaves a tile to the packed engine only if that should save 30 percent of the
time.

Some shapes have a shorter way.
With a single inner index, an output is one fused multiply-add.
With at most 16 outputs, each operand has one set of statistics.
Inner indices that meet only zeros are then taken out first.
With few rows, the dense engine converts ``B`` in blocks of eight columns.

Every step is an integer operation, a power of two, or one rounding.
So the bits do not depend on the CPU, the threads, or the engine.
The scan uses SSE2, AVX2, or NEON, and it looks for AVX2 at run time.
A loop that is expected to be short stays on the calling thread.
The calling thread starts a longer one at once, and threads of the pool join it.

``scripts/certify/exact_product_oracle.py`` checks the compiled library.
It adds the products as Python integers and shares no code with the library.
The exponents of the operands cover wide and narrow ranges.
Some numbers are subnormal, and some are close to the largest one.
Some sums cancel, and some lie halfway between two binary64 numbers.
Every array touches a page without access, so a stray read stops the program.
The code of version 0.11.0 ran on a Xeon Gold 6248R and on an EPYC 7713.
The two runs compared 3.4 million matrix products in every engine and layout.
All 43 billion outputs had the right bits.

Runtime topology and bit-exact dispatch
---------------------------------------

``HardwareTopology::detect`` is a process-wide probe.
It loads ``libhwloc`` with ``dlopen`` and queries counts via hwloc depth calls.
Specifically, it calls ``hwloc_get_type_depth`` and ``hwloc_get_nbobjs_by_depth``.
Cache sizes come from sysfs, avoiding any dependence on ``hwloc_obj`` layout.
Without hwloc, the snapshot fills from sysfs and ``available_parallelism``.
If sysfs is unreadable, ``compile_time_default`` supplies a one-core topology.
``runtime_cpu_profile`` selects Zen 5 AVX-512, AVX2, NEON, or portable tiles.
Selection uses the detected ISA, not the compiler ``-C target-cpu``.

``ExactGemmSelect::Auto`` calls ``output_lattice_exact_gemm``.
With ``std``, that plans the product and queries ``BayesianDispatcher``.
The default policy is ``DispatchPolicy::BayesianLcb``.
The arms are ``BoundedLimb``, ``SparsePanel``, ``OutputLatticeCrt``, and
``OutputLatticeLowByte``.
The first two are the dense and the packed engine.
CRT and low-byte arms require a positive odd-lattice channel count.
The operands settle which of these two fits, and only that one competes.
The context is
``[1, ln(dense), ln(packed), ln(1+bit width), ln(1+channels), ln(1+bytes/L2)]``.
Here ``dense`` and ``packed`` are the expected times of the two engines.
They are the ones that ``Auto`` of ``gemm_exact_residual`` compares.
The size of the L2 cache comes from a short probe that reads sysfs.
It does not load ``libhwloc``, which takes 80 to 300 ms on a machine with 256
hardware threads.
The reward is ``ln(elapsed_ns)``.
Each arm keeps a 6-coefficient Gaussian posterior.
Updates use one rank-1 Sherman-Morrison step with no heap traffic.
A dominance guard drops any arm worse than the best mean by over ``ln(1.8)``.
The posteriors start from a calibration.
``examples/exact_gemm_arms.rs`` timed the arms on 252 products, on one core of a
Ryzen 9 9950X.
``scripts/fit_dispatch_prior.py`` fits the starting coefficients to those times.
The times are in ``benchmarks/results/exact_gemm_arms_9950x.tsv``.
The first choice takes 1.007 times as long as the fastest arm on average, and
1.36 times at worst.
A CRT arm is not the fastest one for any of these products.
``no_std`` skips the bandit and uses ``OutputLatticePlan::recommended_backend``.
Every arm rounds the exact product once, to nearest even.
Changing arms therefore never alters a single output bit.
C11 exposes ``rgsafemath_hardware_topology`` for topology snapshots.
Its ``source`` is 0 compile time, 1 sysfs, or 2 hwloc.
Its ``simd_flags`` bits are 0 avx512f, 1 avx512vnni, 2 avx2, 3 fma, 4 neon.
C11 also exposes ``rgsafemath_dispatcher_reset``.
``rgsafemath_dispatcher_set_policy`` sets 0 analytical or 1 Bayesian LCB.
Code 2 selects Thompson sampling with seed ``0x5A17C0DE``.
Python exposes ``hardware_topology``, ``dispatcher_stats``, ``dispatcher_reset``.
``dispatcher_set_policy`` accepts ``analytical`` or ``analytical_only``.
It also accepts ``bayesian_lcb``, ``lcb``, or ``thompson`` (``beta`` defaults to 0.25).
``benchmarks/results/exact_gemm_9950x.json`` is the Ryzen 9 9950X receipt.
Every engine reports ``bit_exact`` true.
The reference page on the kernels has its times, and a comparison with v0.10.1.
See :doc:`../reference/kernels`.

GPU NVRTC specialization
------------------------

``integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp`` (``rgsm::nvrtc_jit``)
JIT-specializes three kernels through NVRTC: Q16.112 panel quantize, the Q16.112
CRT epilogue, and the 67-limb ReproAcc row sum.
Block size, items per thread, and stage strategy bake into PTX immediates.
``NvrtcJit`` caches the PTX in a process map and on disk under
``$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx`` (or ``/tmp/rgsafemath_nvrtc_cache``).
``FetchMode::PreferCache`` reuses either cache; ``ForceNvrtc`` compiles again.
``GpuBayesianBandit`` picks the launch shape online.
It has 18 arms: block sizes 128, 256, and 512, items per thread 4, 8, and 16,
and stage strategy 0 or 1.
The context is ``[1, ln(1+rows), ln(1+width), ln(1+rows*width)]``.
The reward is ``ln(elapsed_ms * 1e6)``.
``select`` is linear lower confidence bound with ``beta = 1``.
Unpulled arms score LCB ``-1e300``, so the first pass tries every arm once.
Host tables and the bandit still compile under ``RGSM_NVRTC_JIT_NO_CUDA``.
Loading PTX requires ``libnvrtc`` and the CUDA driver.
Receipt ``benchmarks/results/gpu_nvrtc_cub_rtx5070.json`` tests RTX 5070.
That run uses ``sm_120``, CUDA runtime 13.4, and FMAD off.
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
GPU ``ReproAcc`` stays at 0 ULP on forward, reversed, and permuted inputs.

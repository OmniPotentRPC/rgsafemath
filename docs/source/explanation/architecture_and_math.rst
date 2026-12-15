=========================================
Architecture and mathematical foundations
=========================================


.. contents::

``rgsafemath`` unifies four layers of certified IEEE-754 binary64 arithmetic.

1 Layer 1: Error-free transformations and SIMD reduction
--------------------------------------------------------

Knuth's ``TwoSum`` and Dekker's ``TwoProd`` :cite:\`dekkerFloatingpointTechniqueExtending1971\` decompose elementary operations into an exact sum of two floating-point numbers.
Following Ogita, Rump, and Oishi :cite:\`ogitaAccurateSumDot2005\` and Rump :cite:\`rumpUltimatelyFastAccurate2009\`, ``sum2`` and ``dot2`` maintain dual SIMD accumulator lanes (16 parallel ``f64`` lanes under AVX-512F, 8 under AVX2+FMA) and merge them via exact ``Sum2::merge``, hiding instruction latency so 106-bit compensated reductions outperform scalar uncompensated loops by 3--4x.

For software FMA without hardware support, ``exact_fma_ro`` implements the Boldo--Melquiond round-to-odd algorithm :cite:\`boldoEmulationFmaCorrectly2008\`.
Neumaier summation :cite:\`neumaierRundungsfehleranalyseEinigerVerfahren1974\` and arbitrary-order ``sum_k`` / ``dot_k`` cover streaming and extreme condition numbers (:math:`\kappa > 10^{30}`).

2 Layer 2: Ozaki Scheme II CRT matrix multiplication
----------------------------------------------------

Building on error-free matrix splitting :cite:\`ozakiErrorfreeTransformationsMatrix2012\` and Ozaki Scheme II :cite:\`ozakiOzakiSchemeIi2025\`, ``ozaki2_gemm`` scales rows and columns by exact powers of two (eliminating division rounding error), transposes the right operand into a flat contiguous panel, accumulates products in a 4x4 register-tiled ``u64 * u64 -> u128`` kernel over compile-time 31-bit primes, and reconstructs the signed integer inner product via the Chinese Remainder Theorem with outward-rounded entrywise forward-error certificates following Higham's error-analysis framework :cite:\`highamAccuracyStabilityNumerical2002\`.

3 Layer 3: Sollya-certified elementary kernels
----------------------------------------------

``ln_reduced`` evaluates a 32-panel degree-8 Sollya minimax polynomial on :math:`[1, 2]` with exact IEEE-754 bit constants; ``ln_certified`` combines binary exponent splitting with Sterbenz-exact ``ln1p_small`` near :math:`x = 1` to eliminate cancellation across the entire positive binary64 domain, including subnormals.

4 Layer 4: Exact dyadic-rational oracle and interval enclosures
---------------------------------------------------------------

Every kernel is property-tested against ``exact_sum_f64`` and ``exact_dot_f64``, an internal zero-dependency arbitrary-precision dyadic-rational accumulator inspired by exact summation algorithms :cite:\`zhuCorrectRoundingHybrid2009\`.

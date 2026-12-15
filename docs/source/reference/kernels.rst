===============================
Kernel reference and benchmarks
===============================


.. contents::


1 Benchmarks on AMD Ryzen 9 9950X (AVX-512F)
--------------------------------------------

Measured with Criterion on AMD Ryzen 9 9950X (single core, release profile, runtime AVX-512F dispatch):

.. list-table::
   :header-rows: 1

   * - Kernel
     - Input
     - Median time
     - Throughput
     - Notes
   * - ``sum_plain``
     - 65536
     - 23.24 us
     - 2.82 Gelem/s
     - 53-bit uncompensated
   * - ``sum2_seq``
     - 65536
     - 54.69 us
     - 1.20 Gelem/s
     - 106-bit scalar
   * - ``sum2`` (SIMD)
     - 65536
     - 5.92 us
     - 11.08 Gelem/s
     - 3.93x faster than plain
   * - ``dot_plain``
     - 65536
     - 23.93 us
     - 2.74 Gelem/s
     - 53-bit uncompensated
   * - ``dot2_seq``
     - 65536
     - 158.14 us
     - 414 Melem/s
     - 106-bit scalar
   * - ``dot2`` (SIMD)
     - 65536
     - 7.96 us
     - 8.23 Gelem/s
     - 3.01x faster than plain
   * - ``gemm_dot2``
     - 64x64
     - 50.05 us
     - 10.48 GFLOP/s
     - 106-bit compensated
   * - ``ozaki2_gemm``
     - 64x64
     - 610.68 us
     - 859 MFLOP/s
     - Certified entrywise bounds
   * - ``gram_upper_u64``
     - 512x32
     - 69.65 us
     - --
     - Exact u64 integer Gram
   * - ``gram_upper_f64_simd``
     - 512x32
     - 39.56 us
     - --
     - 1.76x faster AVX-512F FMA
   * - ``exp_certified``
     - 1024
     - 14.13 us
     - 13.8 ns/call
     - 0.501 ULP max (no_std, Sollya deg-6)
   * - ``expm1_certified``
     - 1024
     - 14.43 us
     - 14.1 ns/call
     - 0.511 ULP max (no_std, Sollya deg-7)
   * - ``atan_certified``
     - 1024
     - 16.34 us
     - 15.9 ns/call
     - 0.500 ULP max (100% correctly rounded)
   * - ``erfcx_certified``
     - 1024
     - 76.52 us
     - 74.7 ns/call
     - 0.507 ULP (single-branch Möbius (11,11))
   * - ``erfc_certified``
     - 1024
     - 75.16 us
     - 73.4 ns/call
     - 0.618 ULP (subnormal-exact to x=27.25)
   * - ``erf_certified``
     - 1024
     - 28.18 us
     - 27.5 ns/call
     - 0.742 ULP (Sollya deg-19 odd + erfc)
   * - ``lambert_w0_certified``
     - 1024
     - 66.19 us
     - 64.6 ns/call
     - 0.509 ULP (19-term Puiseux-EFT + DD Halley)
   * - ``lambert_wm1_certified``
     - 1024
     - 105.10 us
     - 102.6 ns/call
     - 0.941 ULP (branch-point EFT to -1e-300)
   * - ``phi1_certified``
     - 1024
     - 2.43 us
     - 2.37 ns/call
     - 0.516 ULP (Kassam–Trefethen Sollya deg-12)
   * - ``phi2_certified``
     - 1024
     - 2.68 us
     - 2.62 ns/call
     - 0.512 ULP (Kassam–Trefethen Sollya deg-12)
   * - ``sinpi_certified``
     - 1024
     - 5.25 us
     - 5.13 ns/call
     - 0.605 ULP (IEEE 754-2019 exact zeros)
   * - ``cospi_certified``
     - 1024
     - 5.09 us
     - 4.97 ns/call
     - 0.605 ULP (IEEE 754-2019 exact zeros)
   * - ``log_sum_exp_certified``
     - 1024
     - 7.57 us
     - 7.39 ns/elem
     - Blanchard–Higham–Higham + SIMD Sum2

2 Sollya 8.0, AAA/Möbius, and 216-bit mpmath ULP certification
--------------------------------------------------------------

Audited directly on compiled ``librgsafemath.so`` with ``scripts/certify/verify_ulp.py`` and ``scripts/certify/audit_v020_binary_ulp.py`` against 210--216-bit ``mpmath``:

.. list-table::
   :header-rows: 1

   * - Kernel
     - Domain / points
     - Max ULP
     - Poly / Rational supnorm
   * - ``exp_certified``
     - 110,909 (incl. subnormals)
     - 0.5009
     - 1.35e-19
   * - ``expm1_certified``
     - 100,006
     - 0.5108
     - 1.20e-20
   * - ``atan_certified``
     - 100,216
     - 0.5000
     - 2.00e-22
   * - ``half_minus_atan_over_pi``
     - 100,246 (up to ``3.9e300``)
     - 0.5000
     - 2.00e-22
   * - ``ln_reduced``
     - ``[1, 2)``
     - 0.9661
     - 6.00e-17
   * - ``ln_certified``
     - Full binary64
     - 1.2032
     - 6.00e-17
   * - ``ln1p_certified``
     - ``(-1, inf)``
     - 1.2526
     - 6.00e-17
   * - ``erfcx_certified``
     - 7,001 on ``[0, 1e150]``
     - 0.5074
     - 1.09e-18 (Möbius (11,11))
   * - ``erfc_certified``
     - 5,000 on ``[-5, 27.25]``
     - 0.6181
     - 1.09e-18 (subnormal-exact)
   * - ``erf_certified``
     - 4,001 on ``[-6, 6]``
     - 0.7421
     - 6.66e-20 (Sollya deg-19)
   * - ``lambert_w0_certified``
     - 6,501 on ``[-1/e, 1e100]``
     - 0.5089
     - DD Halley + Puiseux-EFT
   * - ``lambert_wm1_certified``
     - 4,500 on ``[-1/e, -1e-300]``
     - 0.9407
     - DD Halley + Puiseux-EFT
   * - ``phi1_certified``
     - 4,001 on ``[-50, 50]``
     - 0.5163
     - 1.24e-17 (Sollya deg-12)
   * - ``phi2_certified``
     - 4,001 on ``[-50, 50]``
     - 0.5120
     - 1.80e-18 (Sollya deg-12)
   * - ``sinpi_certified``
     - 3,583 on ``[-1e6, 1e6]``
     - 0.6052
     - 1.98e-18 (Sollya deg-13)
   * - ``cospi_certified``
     - 3,583 on ``[-1e6, 1e6]``
     - 0.6052
     - 2.86e-19 (Sollya deg-12)
   * - ``log_add_exp_certified``
     - 3,004 pairs on ``[-1000, 1000]``
     - 0.4996
     - 100% correctly rounded

3 Module summary
----------------

- ``rgsafemath_core::eft``: ``two_sum``, ``fast_two_sum``, ``two_prod``, ``two_prod_fma``, ``exact_fma_ro``, ``Sum2``, ``Neumaier``, ``sum2``, ``dot2``, ``sum_k``, ``dot_k``, ``gemv_dot2``, ``gemm_dot2``, ``csr_dot2_residual``, ``verify_no_fp_contraction``.

- ``rgsafemath_core::ozaki``: ``OzakiMode``, ``OzakiGemm``, ``ozaki2_gemm``, ``ozaki2_dot``, ``gram_upper_u64``, ``gram_upper_f64``, ``gram_upper_f64_simd``, ``gram_upper_ozaki_ii``, ``u64_values_fit_f64``.

- ``rgsafemath_core::elem``: ``ln_reduced``, ``ln_certified``, ``ln1p_certified``, ``exp_certified``, ``expm1_certified``, ``atan_certified``, ``half_minus_atan_over_pi``, ``one_minus_sum``.

- ``rgsafemath_core::special``: ``erfcx_certified``, ``erfc_certified``, ``erf_certified``, ``lambert_w0_certified``, ``lambert_wm1_certified``, ``phi1_certified``, ``phi2_certified``, ``sinpi_certified``, ``cospi_certified``, ``log_add_exp_certified``, ``log_sum_exp_certified``.

- ``rgsafemath_core::cert``: ``gamma``, ``ErrorClass``, ``Interval``, ``exact_sum_f64``, ``exact_dot_f64``.

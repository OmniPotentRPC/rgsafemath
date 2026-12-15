==========
rgsafemath
==========
------------------------------------------------------------------------------------
Certified compensated floating-point, Ozaki Scheme II, and Sollya elementary kernels
------------------------------------------------------------------------------------


.. contents::

``rgsafemath`` consolidates high-performance, certified IEEE-754 numerical kernels into one zero-dependency ``no_std + alloc`` Rust core with first-class bindings for C11, C++20, Fortran 2008, and Python (PyO3 + NumPy).

Every kernel is audited against an infinite-precision dyadic-rational oracle and guarded at runtime and in CI against silent floating-point contraction (``-ffp-contract=fast``, ``-ffast-math``).

1 Highlights
------------

- **SIMD Error-Free Transformations (EFT):** runtime-dispatched AVX-512F, AVX2+FMA, AArch64 NEON, and 4-way unrolled scalar implementations of ``sum2``, ``dot2``, ``gemv_dot2``, ``gemm_dot2``, and ``csr_dot2_residual``.
  On AMD Ryzen 9 9950X (AVX-512F), ``sum2`` reaches 11.1 Gelem/s (3.9x faster than uncompensated scalar summation at 106-bit effective precision) and ``dot2`` reaches 8.2 Gelem/s (3.0x faster than uncompensated scalar dot products).

- **Arbitrary-order compensation:** Ogita--Rump--Oishi ``sum_k`` and ``dot_k`` survive condition numbers beyond :math:`10^{35}`.

- **Boldo--Melquiond exact software FMA:** bitwise-exact round-to-odd ``exact_fma_ro`` and runtime ``verify_no_fp_contraction()``.

- **Ozaki Scheme II CRT GEMM and Gram matrices:** flat contiguous transposed panels, 4x4 register-tiled ``u128`` modular accumulation, exact power-of-two scaling, certified entrywise outward-rounded error bounds, and exact integer Gram kernels (``gram_upper_u64``, ``gram_upper_f64_simd``, ``gram_upper_ozaki_ii``).

- **Sollya-certified elementary functions:** 32-panel degree-8 ``ln_reduced``, full-domain ``ln_certified``, Sterbenz-exact ``ln1p_certified``, and cancellation-free ``half_minus_atan_over_pi`` and ``one_minus_sum``.

- **Verification primitives:** directed-rounding ``Interval``, ``ErrorClass`` budget tracking, and zero-dependency exact dyadic-rational oracles (``exact_sum_f64``, ``exact_dot_f64``).

2 Documentation map
-------------------

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/getting_started_rust
   tutorials/getting_started_python
   tutorials/getting_started_c_cpp_fortran

.. toctree::
   :maxdepth: 2
   :caption: How-to guides

   howto/fp_contraction_guards

.. toctree::
   :maxdepth: 2
   :caption: Reference

   reference/kernels
   reference/bibliography

.. toctree::
   :maxdepth: 2
   :caption: Explanation

   explanation/architecture_and_math

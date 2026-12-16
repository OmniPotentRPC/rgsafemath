===========================================
Guarding against floating-point contraction
===========================================


Error-free transformations (``two_sum``, Veltkamp--Dekker ``two_prod``, and
Boldo--Melquiond ``exact_fma_ro``) rely on IEEE-754 round-to-nearest-even at every
intermediate addition and multiplication.
Aggressive compiler flags such as ``-ffp-contract=fast`` or ``-ffast-math`` fuse
``a * b - p`` into a single FMA instruction or algebraically simplify
``(a + b) - a`` into ``b``, silently destroying the error term.

Built-in protection in rgsafemath
---------------------------------

1. **Rust core:** Rust never performs implicit FP contraction and emits explicit
   SIMD FMA intrinsics only where mathematically exact (``two_prod_fma``).

2. **C++20 header:** ``include/rgsafemath.hpp`` places
   ``#pragma STDC FP_CONTRACT OFF`` (Clang) and ``__attribute__((optimize("-ffp-contract=off")))``
   (GCC) on every inline EFT helper, verified in CI under
   ``-O3 -ffp-contract=fast``.

3. **Runtime CI sentinel:** call
   ``verify_no_fp_contraction()`` (Rust/Python/Fortran) or ``rgsafemath_verify_no_fp_contraction()`` (C/C++) in every downstream test suite to confirm that ``two_sum``,
   ``two_prod``, ``two_prod_fma``, ``exact_fma_ro``, ``sum2``, and ``dot2`` all preserve
   their exact mathematical invariants.

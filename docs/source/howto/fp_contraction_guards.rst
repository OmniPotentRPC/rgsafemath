===========================================
Guarding against floating-point contraction
===========================================


Error-free transformations rely on IEEE-754 nearest-even at every add and mul.
This covers ``two_sum``, Veltkamp--Dekker ``two_prod``, and ``exact_fma_ro``.
The ``exact_fma_ro`` path uses the Boldo--Melquiond round-to-odd algorithm.
Aggressive compiler flags such as ``-ffp-contract=fast`` or ``-ffast-math`` fuse
``a * b - p`` into a single FMA instruction or algebraically simplify
``(a + b) - a`` into ``b``, silently destroying the error term.

Built-in protection in rgsafemath
---------------------------------

1. **Rust core:** Rust never performs implicit FP contraction and emits explicit
   SIMD FMA intrinsics only where mathematically exact (``two_prod_fma``).

2. **C++20 header:** ``include/rgsafemath.hpp`` guards every inline EFT helper.
   Clang uses function-scoped ``#pragma clang fp contract(off)``.
   GCC and MSVC use a zero-instruction register value barrier
   (``rgsafemath::detail::round_barrier``) so ``-O3`` inlining stays enabled and no
   file-scope pragma leaks into consumer translation units.
   CI verifies the header under ``-O3 -ffp-contract=fast``.

3. **Runtime CI sentinel:** call ``verify_no_fp_contraction()`` in Rust and Python.
   Fortran uses the same name.
   C and C++ call ``rgsafemath_verify_no_fp_contraction()``.
   Run it in every downstream test suite.
   It confirms exact invariants for ``two_sum``, ``two_prod``, and ``two_prod_fma``.
   It also checks ``exact_fma_ro``, ``sum2``, and ``dot2``.

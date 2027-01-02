# Guarding against floating-point contraction

An error-free transformation returns a sum or a product together with its rounding error. It needs each addition and each multiplication to round once, to nearest, ties to even. Such functions are `two_sum`, the Veltkamp–Dekker `two_prod`, and `exact_fma_ro`, which rounds to odd after Boldo and Melquiond. Compiler flags can break them without a warning.

## What the flags do

Contraction fuses `a * b - p` into one FMA instruction, which rounds once. GCC does this by default for C++, and for C unless a flag such as `-std=c11` asks for the standard. Clang does it by default within one expression. With `-ffp-contract=fast` it also looks across statements, and ignores the pragmas against it. The CPU that you compile for needs an FMA instruction, so that the flag `-march=native` can change results.

`-ffast-math`, `-Ofast` and `-funsafe-math-optimizations` go further. They allow the compiler to simplify `(a + b) - a` to `b`, and the error term is gone.

## What the library does

### Compiled library

Your flags do not reach it. Rust fuses nothing on its own. The kernels call an FMA instruction only where they want one, as in `two_prod_fma`.

### C++ headers

The compiler builds the inline functions of `rgsafemath.hpp` and `rgsafemath_eigen.hpp` with your flags. There `rgsafemath::detail::round_barrier` sits behind each operation that must not be fused. With GCC and Clang on x86-64 and on 64-bit Arm it is an empty assembly statement. It takes no instruction, and the functions are still inlined. A loop with such a statement does not vectorize. An x86 target without FMA instructions cannot fuse. `rgsafemath_geometry.hpp` omits the statement there. With SSE4.1, so do `nearest_period_inline` and `round_inline`. On other targets the number goes through a `volatile` variable. Clang also reads `#pragma clang fp contract(off)` inside these functions. No pragma reaches your own code. Clang does the same under the options of MSVC, as `clang-cl`. Other compilers, such as MSVC, get no barrier, so turn contraction off there. The scalar headers `rgsafemath_scalar.hpp`, `rgsafemath_log.hpp` and `rgsafemath_exact.hpp` return the same bits under `-ffast-math` too. Pass that flag to the compiler only. At the link step GCC and Clang add start-up code that flushes subnormal numbers to zero.

### Highway kernels

Compile `integrations/highway/rgsafemath_highway.cc` with `-ffp-contract=off`, as CMake and Meson do.

This table says which inline functions keep their bits. It applies to GCC 11 to 16 and Clang 14 to 24 on x86-64, with and without AVX2 and AVX-512:

| Inline functions of the C++ headers | contraction | `-ffast-math` |
|----|----|----|
| `two_sum_inline`, `two_prod_fma_inline`, `Sum2` | same bits | other bits |
| `dot2_rows`, `blue_norm2_rows`, stencils | same bits | other bits |
| `nearest_period_inline`, `round_inline` and the other rounding functions | same bits | other bits |
| `LowerCell`, `squared3` and `norm3` of `rgsafemath_geometry.hpp` | same bits | other bits |
| `dd64` and `Interval` of `rgsafemath_eigen.hpp` | same bits | other bits |
| `rgsafemath_scalar.hpp`, `rgsafemath_log.hpp`, `rgsafemath_exact.hpp` | same bits | same bits (compile only) |
| `dot_plain_simd`, `norm2_plain`, `dot_plain_unguarded3`, `norm2_plain_unguarded3` | other bits | other bits |
| `dot3`, `cross3` and the other products of `rgsafemath_geometry.hpp` | other bits | other bits |

The functions in the last two rows are ordinary sums. They promise no error term and no particular bits. `round_below_2p52_inline` takes a number that is already rounded. Give it a product through `rounded_inline`. In a file for plain x86-64, a function with `target("fma")` can fuse products. The functions of `rgsafemath.hpp` with an error term keep their bits there too. Those of `rgsafemath_geometry.hpp` do not. Compile such a file with `-mfma` instead, or with `-ffp-contract=off`. For the others, compile without `-ffast-math`, `-Ofast` and `-funsafe-math-optimizations`, or call the functions of the C library.

## How to check a build

`verify_no_fp_contraction()` in Rust, Python and Fortran tests the compiled library. In C and C++ it is `rgsafemath_verify_no_fp_contraction()`. It compares `two_sum`, `two_prod`, `two_prod_fma`, `exact_fma_ro`, `sum2` and `dot2` with known results. Run it once in the tests of your program.

It does not see the flags of your own files. This test does:

``` cpp
#include "rgsafemath.hpp"

bool flags_keep_error_terms() {
    volatile double big = 1.0, small = 0x1p-60;
    const auto [sum, error] = rgsafemath::two_sum_inline(big, small);
    return sum == 1.0 && error == 0x1p-60;
}
```

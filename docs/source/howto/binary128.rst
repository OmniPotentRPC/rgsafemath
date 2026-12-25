Optional binary128 path
=======================

The binary128 path is an IEEE 754 binary128 encoding.
It has one sign bit, a 15-bit exponent, and a 113-bit significand.
The encoding is the same on every platform.
Platform ``long double`` is binary128 on aarch64 Linux.
On x86_64, ``long double`` is the 80-bit extended format.
The stored binary128 value is this two-limb encoding on every platform.
The float64 kernels stay the defaults.
The module is part of the library build.
There is no separate Cargo feature to turn it off.

Constants
---------

Build constants from decimal or hexadecimal strings.
The parser rounds the text directly into binary128.
A constant such as 0.1 is not rounded through float64 first.
Its bits are ``hi`` ``0x3ffb999999999999`` and ``lo`` ``0x999999999999999a``.

Options
-------

``Binary128Opts`` selects arithmetic, accumulation, and blocking.
It also selects the thread count, the SIMD tier, prefetch, and streaming.
``share`` is the element count per worker before a split.
Zero keeps the built-in floor, so a short slice stays on the caller.
Square root uses a lower floor than the other elementwise slices.
Correctly rounded nearest-even arithmetic is the default.
An invalid operation returns the positive canonical quiet NaN.
A NaN operand keeps its sign and payload, and the first NaN wins.

Kernels
-------

AVX2 and AVX-512 add same-sign normals in registers and match the scalar bits.
Opposite-sign normals use that same correctly rounded path.
SSE2 and NEON move each value through vector loads and stores.
Multiplication, division, square root, and fma use those lanes.
An odd tail stays on the scalar kernel.
The plain dot and the matrix product use that same fused multiply-add.
The blocked and unblocked products apply it in ``k`` order, so they match.
A reproducible product whose exponents fit in one 384-bit window adds those
exact products with AVX-512 IFMA on x86_64.
The rounded bits match the scalar window.
A wide nonnegative reproducible dot whose largest product is at least 2^16384 is
positive infinity.
Toward zero, that dot is the largest finite value.
The plain product packs ``B`` by columns into panels of 16 columns.
On x86_64 with ``std``, the pack needs BMI2 and ``k`` of at most 1024.
Every entry is at least 1 and below 2.
Other builds and other inputs skip the pack.
A panel of 16 columns at ``k = 1024`` is 256 KiB.
Each output stays one chain along ``k``.
A thread owns the rows it writes.
Those rows are not padded out to a kernel width.
The compiler conversion uses the compiler's 113-bit binary128 type.
GCC names that type ``__float128`` on x86 and ``_Float128`` elsewhere.
Clang names ``__float128`` where that keyword exists.
Clang on aarch64 Linux names ``long double``.

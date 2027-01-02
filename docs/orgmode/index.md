# rgsafemath

Rust, C11, C++20, and Python export the kernel families. The functions of `statistics` and the Cholesky factor are in Rust, C11, and C++20. Fortran 2008 binds the same names where a wrapper exists. Python adds PEP 561 typing. The same extension builds for Pyodide as a PyEmscripten wheel. The core library also builds for `wasm32-unknown-unknown`.

## Direct answers to common questions

Evaluating `rgsafemath` against Ozaki Scheme II or 1:64-FP64 AI GPUs? See or pick a question below.

## Seven-layer architecture

Each kind of function has its own reference. Sums and products are compared with exact integer arithmetic. Elementary, special and statistics functions are compared with 256-bit `mpmath` or MPFR. `verify_no_fp_contraction` tells whether a build keeps its error terms, see .

## Quickstart

## Documentation map

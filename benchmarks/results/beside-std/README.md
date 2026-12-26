# Elementary functions beside the Rust standard library

The Criterion group `beside_std` of `crates/rgsafemath-core/benches/safemath_bench.rs` evaluates each function at 1024 arguments of one interval.
It times the function of the standard library, the certified function, and its slice where there is one.
The standard library has no error function.

`criterion-ryzen-9950x.tsv` has the median of every round and the smallest of them, in nanoseconds per number.
The page `docs/orgmode/reference/kernels.org` shows the smallest.
Other jobs ran on the other cores, and the slowest round takes up to 2.1 times as long as the fastest one.

Two revisions took turns on one core, both with the benchmark program of `711ca71`.
In `711ca71` the tests that pick the vector code of a slice are inline.
In `b2bd527` they are not, and of the functions the seven with such a test ran there.

| | |
|---|---|
| CPU | AMD Ryzen 9 9950X, with AVX-512F in the slices |
| Compiler | Rust 1.95.0 for baseline x86-64, `opt-level = 3`, thin LTO, one codegen unit |
| Standard library | calls glibc 2.43, but computes `asinh`, `acosh` and `atanh` with `hypot`, `ln_1p` and `ln` |

To repeat it:

```bash
taskset -c 2 cargo bench -p rgsafemath-core --bench safemath_bench -- '^beside_std/' --warm-up-time 0.5 --measurement-time 1
```

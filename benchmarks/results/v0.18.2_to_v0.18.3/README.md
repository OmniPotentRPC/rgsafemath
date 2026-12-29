# Exponential timings on one physical core

The two libraries are rgsafemath 0.18.2 and 0.18.3. Both used the release
profile, Rust 1.100.1 and the `par` feature. The processor was a Xeon Gold
6248R with AVX-512F. GCC 12.4 compiled the C caller. Each number is a time
per input through the C ABI. Measure both libraries on the same core.

Build each library from its tag and retain the two shared objects as
`old.so` and `new.so`. Run the comparison program from 0.18.3.

```sh
cargo build --release --locked -p rgsafemath-capi --features par
cc -O2 benchmarks/bench_compare.c -ldl -lm -o bench_compare
./bench_compare old.so new.so scalars
./bench_compare old.so new.so slices
./bench_compare old.so new.so slice-blocks
```

## Fixed inputs

The caller times one block of 1024 values in 1001 rounds per row, alternating
the library called first. The two time columns are the medians of those
rounds. A separate comparison counts differences over 200 more blocks.
A difference between releases alone says nothing about which value is right.

In `scalars-1.tsv` and `scalars-4.tsv`, `old_ns` refers to 0.18.2. Runs 2
and 3 reverse the library arguments, so `new_ns` refers to 0.18.2 there.
The four `slices` files use the same order. Take the median of the four
medians for each release. For example, on [-0.02, 0.02], scalar `expm1`
took 17.72 and 9.9475 ns, and vector `expm1` took 1.5985 and 1.3545 ns.
The fixed vector of `exp` inputs on [-706, 706] took 1.0145 and 1.0585 ns.

## Fresh inputs

`blocks-1.tsv` uses the two libraries in version order and `blocks-2.tsv`
reverses them. Each file starts with the ordinary slices table and draws 63
more blocks from the same stream. Pair corresponding rows. Average the two
times for each library within each block and take the median across blocks.
The first wide-range block still cost more on 0.18.3. Including that block,
58 of 64 took less time on 0.18.3.

| Slice | Arguments | 0.18.2 ns | 0.18.3 ns | Blocks faster on 0.18.3 |
| --- | --- | ---: | ---: | ---: |
| exp | -706 to 706 | 0.960025 | 0.92465 | 58 |
| exp | -20 to 4 | 0.96070 | 0.92465 | 59 |
| exp | -745 to -708.4 | 63.1775 | 23.835 | 64 |
| expm1 | -0.02 to 0.02 | 1.487 | 1.2775 | 51 |
| expm1 | 45 to 80 | 11.255 | 1.977 | 64 |
| log_sum_exp | -20 to 20 | 3.95175 | 3.19825 | 64 |

## Independent values

Run the binary64 oracle against 0.18.3. With seed 913 the three groups
contain 1,005,621 subnormal-range inputs, 1,393,290 further `exp` inputs
and 3,204,785 `expm1` inputs. Scalar and slice results matched MPFR 4.2.2
on all three groups. The counts include repeated inputs at the transitions.

```sh
uv run --script scripts/certify/exp_oracle.py ./new.so --seed 913 --count 1000000
```

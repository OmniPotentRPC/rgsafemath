# Timings of v0.11.0 against v0.10.1

`benchmarks/bench_compare.c` loads both builds of the C library into one process and calls them in turn.
A row gives the median time of each library over 7 to 1001 rounds, the ratio of the medians, and how many outputs differ.
A ratio above 1 means that v0.11.0 is faster.

| Name in the files | CPU | Vector instructions used | Compiler of the benchmark | Load |
|---|---|---|---|---|
| `ryzen-9950x` | AMD Ryzen 9 9950X | AVX-512 | GCC 16.2.1 | other jobs ran on the other cores |
| `xeon-6248r` | 2x Intel Xeon Gold 6248R | AVX-512 | GCC 15.2.0 | none |
| `epyc-7713` | 2x AMD EPYC 7713 | AVX2 | GCC 15.2.0 | other jobs ran on the other cores |

Both libraries are release builds with Rust 1.100.1 for baseline x86-64, without `-C target-cpu`.
Files that end in `-1` come from one pinned core with `RAYON_NUM_THREADS=1`.
Files that end in `-8` come from eight threads with a pause of 100 microseconds before each sample, and leave out the tiles with fewer than 8000 products `m k n`.

## Files

- `products-*.tsv`: exact matrix products on the tiles of `benchmarks/product_tiles.txt`.
  `limbs` is `exact_gemm` with the dense engine, `sparse` is `exact_gemm` with the packed engine, and `residual` is `gemm_exact_residual`.
  `bits` is the distance from the lowest bit of any product to the leading one, `active` counts the nonzero entries of `A`, and `live` counts the products of two nonzero entries.
- `scalars-*.tsv`, `slices-*.tsv`: functions of one number, and slices of 1024 numbers, in nanoseconds per number.
  Outputs differ where v0.11.0 has new kernels.
- `engines-*.tsv`: both engines of v0.11.0 alone, in microseconds, on one thread.
- `threads-*.tsv`: v0.11.0 on one and on eight threads, in microseconds.
  The columns that end in `idle` have a pause of 2 milliseconds before each sample, after which the threads of the pool are asleep.
- `first-*.tsv`: `exact_gemm` with the automatic choice of the engine, as mean times over the first products of a process, in microseconds.
- `criterion-ryzen-9950x.tsv`: Criterion medians of `crates/rgsafemath-core/benches/safemath_bench.rs`, in nanoseconds per benchmark.
  Three runs of each version took turns on one core.

To repeat a table:

```bash
cc -O2 -o bench_compare benchmarks/bench_compare.c -ldl -lm
RAYON_NUM_THREADS=1 taskset -c 2 ./bench_compare OLD.so NEW.so products < benchmarks/product_tiles.txt
RAYON_NUM_THREADS=8 ./bench_compare OLD.so NEW.so products 100 < benchmarks/product_tiles.txt
awk '/^#/ || $5 == 1' benchmarks/product_tiles.txt |
  RAYON_NUM_THREADS=1 taskset -c 2 ./bench_compare OLD.so NEW.so first
```

## Exact products

No output differs in any of the 6147 rows.
The table has the geometric mean of the ratios, then the smallest and the largest one.

| CPU, threads | Tiles | `limbs` | `sparse` | `residual` |
|---|---|---|---|---|
| Ryzen 9 9950X, 1 | 451 | 5.27 (0.90 to 782) | 2.92 (0.94 to 152) | 3.20 (0.91 to 327) |
| Xeon Gold 6248R, 1 | 451 | 4.57 (0.78 to 430) | 2.90 (0.97 to 144) | 3.00 (1.03 to 191) |
| EPYC 7713, 1 | 451 | 4.76 (0.89 to 660) | 2.91 (0.97 to 141) | 3.13 (1.03 to 335) |
| Xeon Gold 6248R, 8 | 348 | 4.76 (1.14 to 17.7) | 3.13 (1.09 to 21.9) | 3.20 (1.06 to 21.1) |
| EPYC 7713, 8 | 348 | 5.64 (1.16 to 20.6) | 3.33 (0.87 to 20.6) | 3.55 (0.89 to 18.6) |

The largest ratios belong to tiles with few outputs, a single inner index, or inner indices that meet only zeros.
By the time that v0.10.1 needs on one core of the Ryzen 9 9950X, the geometric means are:

| Time of v0.10.1 | `limbs` | `sparse` | `residual` |
|---|---|---|---|
| below 1 us | 2.46 | 2.20 | 2.00 |
| 1 to 10 us | 2.69 | 2.08 | 2.00 |
| 10 to 100 us | 5.29 | 3.06 | 2.95 |
| 0.1 to 1 ms | 8.72 | 4.99 | 5.73 |
| 1 ms and more | 6.01 | 2.98 | 3.71 |

### Tiles that v0.10.1 finishes sooner

| CPU, threads | Kernel | Tile, spread, density | v0.10.1 | v0.11.0 |
|---|---|---|---|---|
| Ryzen 9 9950X, 1 | `limbs` | 4x32x8, 40, 0.5 | 2.71 us | 3.00 us |
| | `sparse` | 4x32x8, 40, 0.5 | 2.24 us | 2.38 us |
| | `residual` | 4x32x8, 40, 0.5 | 2.24 us | 2.47 us |
| | `sparse` | 8x8x8, 40, 1 | 2.55 us | 2.57 us |
| Xeon Gold 6248R, 1 | `limbs` | 4x32x8, 40, 0.5 | 4.30 us | 5.49 us |
| | `limbs` | 5x64x5, 40, 0.5 | 6.76 us | 7.58 us |
| | `sparse` | 8x8x8, 80, 1 | 4.77 us | 4.92 us |
| EPYC 7713, 1 | `limbs` | 4x32x8, 40, 0.5 | 3.69 us | 4.13 us |
| | `limbs` | 8x64x8, 40, 0.5 | 10.9 us | 11.2 us |
| | `sparse` | 8x8x8, 40, 1 | 3.69 us | 3.78 us |
| | `sparse` | 8x8x8, 80, 1 | 3.81 us | 3.84 us |
| EPYC 7713, 8 | `sparse` | 64x64x2, 125, 1 | 43.5 us | 49.9 us |
| | `sparse` | 64x64x2, 180, 1 | 47.6 us | 50.8 us |
| | `sparse` | 2048x2x2, 0, 1 | 102 us | 106 us |
| | `residual` | 2048x2x2, 0, 1 | 102 us | 115 us |

### Choice of the engine

`Auto` takes the engine with the lower expected time.
Over the 411 tiles of `engines-*.tsv` with more than one inner index, more than 16 outputs and at least one product, that choice takes 1.004 times as long as the faster engine on the Xeon Gold 6248R (geometric mean) and 1.19 times at worst.
On the EPYC 7713, which had no part in the fit of the cost constants, it takes 1.006 times as long, and 1.33 times at worst.

### The automatic choice from a cold start

`exact_gemm` with `RGSAFEMATH_EXACT_GEMM_AUTO` learns from the times of its own products which engine to take.
`first-*.tsv` has the mean time over the first products of a process, for the 136 tiles without zeros.
Each tile runs in a process of its own.
Both libraries form it 300 times in turn, or fewer times if it is long, but at least five times.
The first call is part of the mean, so the probe of the CPU counts too.
No output differs, and no mean is longer than that of v0.10.1.
The last three columns are tiles of spread 0.

| CPU | v0.10.1 over v0.11.0 | 4x4x4 | 32x32x32 | 256x256x256 |
|---|---|---|---|---|
| Ryzen 9 9950X | 21.2 (1.48 to 926) | 41.4 to 0.76 us | 733 to 18.5 us | 37.5 to 6.28 ms |
| Xeon Gold 6248R | 27.7 (1.63 to 865) | 174 to 2.04 us | 1990 to 40.8 us | 189 to 13.7 ms |
| EPYC 7713 | 19.3 (1.92 to 876) | 346 to 2.16 us | 438 to 57.8 us | 61.7 to 19.0 ms |

v0.10.1 loaded `libhwloc` for its first product and counted the whole machine, which takes about 3.5 ms on the Ryzen 9 9950X and 80 to 300 ms on the EPYC 7713.
Its dispatcher also credited the time of one CRT engine to the other one, so it kept taking a slow engine.

### Eight threads against one

A loop stays on the calling thread if it is expected to take less than 40 microseconds.
The table has the geometric mean of the time on one thread over the time on eight, and the smallest ratio.
Tiles are grouped by their time on one thread.

| Time on one thread | Xeon Gold 6248R | after 2 ms of idling | EPYC 7713 | after 2 ms of idling |
|---|---|---|---|---|
| 40 to 100 us | 0.96 (0.50) | 0.94 (0.46) | 1.20 (0.99) | 1.09 (0.99) |
| 100 to 400 us | 1.14 (0.81) | 0.95 (0.70) | 1.60 (0.99) | 1.39 (0.93) |
| 0.4 to 2 ms | 1.45 (0.88) | 1.33 (0.86) | 3.29 (1.88) | 2.83 (1.23) |

On the Xeon Gold 6248R, waking a thread that has slept takes 50 to 100 microseconds.
There, eight threads are slower than one for many products that take less than 400 microseconds on one thread.
Set `RAYON_NUM_THREADS=1` in a program that forms only such products now and then.

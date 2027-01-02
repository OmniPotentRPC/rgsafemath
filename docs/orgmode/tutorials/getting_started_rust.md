# Getting started with Rust

Add `rgsafemath-core` to your `Cargo.toml`:

``` toml
[dependencies]
rgsafemath-core = "0.29"
```

For `no_std + alloc` targets, disable default features:

``` toml
[dependencies]
rgsafemath-core = { version = "0.29", default-features = false }
```

Optional Cargo features:

- `std` (default): runtime AVX-512F / AVX2+FMA detection and `mul_add`.
- `par`: threads of the Rayon pool share long loops. These are matrix products and residuals, dot products and norms of many rows, stencils, slices of binary128 numbers, and the slices with the suffix `_parallel`. A short loop stays on the calling thread. The number of threads does not change a bit of the result. Only the plain reductions and `fused_norm_dot_parallel` make no such promise.
- `portable`: intervals round outwards in software, also on a CPU with AVX-512F.
- `ndarray`: typed `ndarray::ArrayView1` / `ArrayView2` adapters.
- `serde`: serialization for `OzakiMode`, `OzakiGemm`, `Interval`, and `ErrorClass`.

## Basic usage

``` rust
use rgsafemath_core::{
    dot2, ozaki2_gemm, sum2, sum_k, verify_no_fp_contraction, OzakiMode,
};

assert!(verify_no_fp_contraction());

let xs = [1.0e16, 1.0, -1.0e16, 2.0];
let ys = [1.0, 3.0, 1.0, 2.0];
assert_eq!(sum2(&xs), 3.0);
assert_eq!(dot2(&xs, &ys), 7.0);

// Survives condition numbers beyond 10^35 using K=4 fold compensation.
let extreme = [1.0e35, 1.0e18, 1.0, -1.0e35, -1.0e18];
assert_eq!(sum_k(&extreme, 4), 1.0);

// Entrywise certified Ozaki Scheme II GEMM.
let a = [1.0e16, 1.0, 2.0, 3.0];
let b = [1.0, 0.0, -1.0e16, 1.0];
let res = ozaki2_gemm(&a, &b, 2, 2, 2, OzakiMode::Certified);
let bounds = res.abs_bound.as_ref().unwrap();
assert!(res.value[0].abs() <= bounds[0]);
```

## Correctly rounded residual and exact GEMM

`gemm_exact_residual` writes `C - A*B` with one binary64 nearest-even rounding. Row-major shapes are `A (m, k)`, `B (k, n)`, and `C` / `out (m, n)`. `exact_gemm_dispatch` returns exact `A*B` with one final rounding. `ExactGemmSelect::Auto` takes the way with the lowest expected time. Both functions certify most outputs without exact sums. All four engines agree bit for bit on every finite input. `BoundedLimb` takes a dot product for every output. `SparsePanel` keeps only the nonzero entries. Use `OutputLatticeCrt` or `OutputLatticeLowByte` for output-lattice CRT.

``` rust
use rgsafemath_core::{exact_gemm_dispatch, gemm_exact_residual, ExactGemmSelect};

let a = [1.0e16, 1.0, 2.0, 3.0];
let b = [1.0, 0.0, -1.0e16, 1.0];
let mut residual = [0.0; 4];
gemm_exact_residual(
    &[1.0, 0.0, 0.0, 1.0],
    &a,
    &a,
    2,
    2,
    2,
    &mut residual,
)
.unwrap();
assert_eq!(residual, [0.0, 0.0, 0.0, 0.0]);

let auto = exact_gemm_dispatch(&a, &b, 2, 2, 2, ExactGemmSelect::Auto).unwrap();
let limbs = exact_gemm_dispatch(&a, &b, 2, 2, 2, ExactGemmSelect::BoundedLimb).unwrap();
let sparse = exact_gemm_dispatch(&a, &b, 2, 2, 2, ExactGemmSelect::SparsePanel).unwrap();
let crt = exact_gemm_dispatch(&a, &b, 2, 2, 2, ExactGemmSelect::OutputLatticeCrt).unwrap();
let low = exact_gemm_dispatch(&a, &b, 2, 2, 2, ExactGemmSelect::OutputLatticeLowByte).unwrap();
assert_eq!(auto, limbs);
assert_eq!(auto, sparse);
assert_eq!(auto, crt);
assert_eq!(auto, low);
assert_eq!(auto[0], 0.0);
assert_eq!(auto[1], 1.0);
assert_eq!(auto[3], 3.0);
```

## Runtime topology and the Bayesian dispatcher

These calls need the default `std` feature. `HardwareTopology::detect` probes once per process via hwloc or sysfs. Cache sizes come from sysfs, with a compile-time fallback. `global_dispatcher_set_policy` updates the policy and keeps the posterior. The default policy is `DispatchPolicy::BayesianLcb { beta: 0.25 }`. `global_dispatcher_stats` returns arm counts in `ExactGemmArm::ALL` order.

``` rust
use rgsafemath_core::{
    global_dispatcher_set_policy, global_dispatcher_stats, DispatchPolicy, HardwareTopology,
    TopologySource,
};

let topo = HardwareTopology::detect();
assert!(matches!(
    topo.source,
    TopologySource::Hwloc | TopologySource::Sysfs | TopologySource::CompileTime
));
assert!(topo.logical_cpus >= 1);

global_dispatcher_set_policy(DispatchPolicy::BayesianLcb { beta: 0.25 });
let stats = global_dispatcher_stats();
assert!(matches!(stats.policy, DispatchPolicy::BayesianLcb { beta } if beta == 0.25));
```

## Tight intervals and OrderedF64

On finite inputs, `add_interval`, `sub_interval`, `mul_interval`, `div_scalar` and `square` round endpoints outward by at most one ULP.

Use `ln` to add positive factors in log space. Call `exp` on the sum to recover bounds on the product. Both maps enclose the real result. Their series can span multiple binary64 steps. For example, the square root of a measured ratio between 4 and 9 lies between 2 and 3. `OrderedF64` is opt-in and indexes operands by logical position. `to_wire` and `from_wire` use the canonical `RGO1` layout. Insertion order does not change `finish`.

``` rust
use rgsafemath_core::{Interval, OrderedF64, OrderedOp};

let p = 0.1_f64 + 0.2_f64;
let iv = Interval::point(0.1).add_interval(Interval::point(0.2));
assert!(iv.is_finite());
assert_eq!((iv.lo, iv.hi), (p.next_down(), p));
assert_eq!(Interval::new(-1.0, 2.0).square(), Interval::new(0.0, 4.0));

let ratio = Interval::new(4.0, 9.0);
let root = ratio.ln().div_scalar(2.0).exp();
assert!(root.lo <= 2.0 && root.hi >= 3.0);

let mut left = OrderedF64::new(7, 2, OrderedOp::Sum).unwrap();
let mut right = OrderedF64::new(7, 2, OrderedOp::Sum).unwrap();
left.push(0, 1.0).unwrap();
right.push(1, 2.0).unwrap();
left.merge(&right).unwrap();
assert_eq!(left.finish().unwrap(), 3.0);
let wire = left.to_wire().unwrap();
assert_eq!(&wire[..4], b"RGO1");
assert_eq!(OrderedF64::from_wire(&wire).unwrap().finish().unwrap(), 3.0);
```

## Goal-certified posterior bounds

`goal_cert_gp_posterior` bounds posterior mean and variance for `X ~ K^{-1} B`. `K` must dominate a strictly positive diagonal noise floor. All matrices use row-major layout. `m_rhs` counts the training column plus query columns, so `m_rhs >` 2=. `goal_cert_pcg_refine` runs selective PCG from a coarse factor `L`. It stops once every query meets `(tau_mu, tau_var)`.

``` rust
use rgsafemath_core::{goal_cert_gp_posterior, goal_cert_pcg_refine};

let k = [4.0, 0.0, 0.0, 4.0];
let b = [4.0, 0.0, 0.0, 4.0];
let x = [1.0, 0.0, 0.0, 1.0];
let noise = [1.0, 1.0];
let k_star = [4.0];
let post = goal_cert_gp_posterior(&k, &b, &x, &noise, &k_star, 2, 2).unwrap();
assert_eq!(post.num_queries, 1);
assert_eq!(post.mean_half_width[0], 0.0);
assert_eq!(post.var_width[0], 0.0);

let l = [2.0, 0.0, 0.0, 2.0];
let refined = goal_cert_pcg_refine(
    &k, &noise, &l, &b, &k_star, 1.0e-8, 1.0e-12, 4, 2, 2,
)
.unwrap();
assert!(refined.converged);
assert_eq!(refined.bounds.mean_half_width[0], 0.0);
```

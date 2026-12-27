// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rgsafemath_core as rg;
use rgsafemath_core::{
    OzakiMode, atan_certified, cospi_certified, cospi_certified_slice, dot_plain, dot2, dot2_seq,
    erf_certified, erfc_certified, erfcx_certified, erfcx_certified_slice, exp_certified,
    exp_certified_slice, expm1_certified, gemm_dot2, gram_upper_f64, gram_upper_f64_simd,
    gram_upper_ozaki_ii, gram_upper_u64, lambert_w0_certified, lambert_wm1_certified, ln_certified,
    ln_certified_slice, ln_fast, ln_fast_slice, log_sum_exp_certified, ozaki2_gemm, phi1_certified,
    phi1_certified_slice, phi2_certified, phi2_certified_slice, repro_dot, repro_sum,
    sinpi_certified, sinpi_certified_slice, sum_plain, sum2, sum2_seq,
};
use std::hint::black_box;

fn bench_sum_and_dot(c: &mut Criterion) {
    let mut group = c.benchmark_group("sum_and_dot");
    for &n in &[256usize, 4096, 65536] {
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let y: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.61).cos()).collect();
        group.throughput(Throughput::Elements(n as u64));

        group.bench_with_input(BenchmarkId::new("sum_plain", n), &n, |b, _| {
            b.iter(|| sum_plain(black_box(&x)))
        });
        group.bench_with_input(BenchmarkId::new("sum2_seq", n), &n, |b, _| {
            b.iter(|| sum2_seq(black_box(&x)))
        });
        group.bench_with_input(BenchmarkId::new("sum2_simd", n), &n, |b, _| {
            b.iter(|| sum2(black_box(&x)))
        });
        group.bench_with_input(BenchmarkId::new("repro_sum_simd", n), &n, |b, _| {
            b.iter(|| repro_sum(black_box(&x)))
        });
        group.bench_with_input(BenchmarkId::new("dot_plain", n), &n, |b, _| {
            b.iter(|| dot_plain(black_box(&x), black_box(&y)))
        });
        group.bench_with_input(BenchmarkId::new("dot2_seq", n), &n, |b, _| {
            b.iter(|| dot2_seq(black_box(&x), black_box(&y)))
        });
        group.bench_with_input(BenchmarkId::new("dot2_simd", n), &n, |b, _| {
            b.iter(|| dot2(black_box(&x), black_box(&y)))
        });
        group.bench_with_input(BenchmarkId::new("repro_dot_simd", n), &n, |b, _| {
            b.iter(|| repro_dot(black_box(&x), black_box(&y)))
        });
    }
    group.finish();
}

/// `a b` as in the vector kernels, for one element. A program that runs on every CPU of its
/// architecture calls a function for each `mul_add`.
fn dd_times(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let p = a[0] * b[0];
    let e = a[0].mul_add(b[0], -p);
    let cross = a[1].mul_add(b[0], a[0].mul_add(b[1], a[1] * b[1]));
    rg::fast_two_sum(p, e + cross).into()
}

/// `a + b` as in the vector kernels, for one element.
fn dd_plus(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let (s, e) = rg::two_sum(a[0], b[0]);
    let (t, f) = rg::two_sum(a[1], b[1]);
    let (s, e) = rg::fast_two_sum(s, e + t);
    rg::fast_two_sum(s, f + e).into()
}

/// `a / b` as in the vector kernels, for one element.
fn dd_over(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let q = a[0] / b[0];
    let p = b[0] * q;
    let e = b[0].mul_add(q, -p);
    let (p, e) = rg::fast_two_sum(p, b[1].mul_add(q, e));
    rg::fast_two_sum(q, ((a[0] - p) + (a[1] - e)) / b[0]).into()
}

fn bench_double_double(c: &mut Criterion) {
    let mut group = c.benchmark_group("double_double");
    let pair = |x: f64| [x, x * 1e-17];
    for &n in &[18usize, 1024] {
        let x: Vec<[f64; 2]> = (0..n).map(|i| pair((i as f64 * 0.37).sin())).collect();
        let y: Vec<[f64; 2]> = (0..n).map(|i| pair((i as f64 * 0.61).cos())).collect();
        let mut out = y.clone();
        group.throughput(Throughput::Elements(n as u64));

        group.bench_with_input(BenchmarkId::new("dd_dot", n), &n, |b, _| {
            b.iter(|| rg::dd_dot(black_box(&x), black_box(&y)))
        });
        group.bench_with_input(BenchmarkId::new("dd_axpy", n), &n, |b, _| {
            b.iter(|| rg::dd_axpy(black_box(pair(1e-9)), black_box(&x), &mut out))
        });
        group.bench_with_input(BenchmarkId::new("dd_divide", n), &n, |b, _| {
            b.iter(|| rg::dd_divide(&mut out, black_box(pair(1.0))))
        });
        group.bench_with_input(BenchmarkId::new("one_by_one_dot", n), &n, |b, _| {
            b.iter(|| {
                let terms = black_box(&x).iter().zip(black_box(&y));
                terms.fold([0.0; 2], |sum, (&x, &y)| dd_plus(sum, dd_times(x, y)))
            })
        });
        group.bench_with_input(BenchmarkId::new("one_by_one_axpy", n), &n, |b, _| {
            b.iter(|| {
                let a = black_box(pair(1e-9));
                for (&x, y) in black_box(&x).iter().zip(&mut out) {
                    *y = dd_plus(*y, dd_times(a, x));
                }
                black_box(&mut out);
            })
        });
        group.bench_with_input(BenchmarkId::new("one_by_one_divide", n), &n, |b, _| {
            b.iter(|| {
                let a = black_box(pair(1.0));
                for y in &mut out {
                    *y = dd_over(*y, a);
                }
                black_box(&mut out);
            })
        });
    }
    group.finish();
}

fn bench_gemm_and_ozaki(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm_and_ozaki");
    for &n in &[32usize, 64, 128] {
        let a: Vec<f64> = (0..n * n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let b: Vec<f64> = (0..n * n).map(|i| ((i as f64) * 0.29).cos()).collect();
        let mut out = vec![0.0; n * n];
        group.throughput(Throughput::Elements((2 * n * n * n) as u64));

        group.bench_with_input(BenchmarkId::new("gemm_dot2_simd", n), &n, |bn, &sz| {
            bn.iter(|| {
                gemm_dot2(
                    black_box(&a),
                    black_box(&b),
                    sz,
                    sz,
                    sz,
                    black_box(&mut out),
                )
            })
        });
        group.bench_with_input(
            BenchmarkId::new("ozaki2_gemm_certified", n),
            &n,
            |bn, &sz| {
                bn.iter(|| {
                    ozaki2_gemm(
                        black_box(&a),
                        black_box(&b),
                        sz,
                        sz,
                        sz,
                        OzakiMode::Certified,
                    )
                })
            },
        );
    }
    group.finish();
}

fn bench_gram_and_elem(c: &mut Criterion) {
    let mut group = c.benchmark_group("gram_and_elem");
    let rows = 512usize;
    let cols = 32usize;
    let data: Vec<u16> = (0..rows * cols)
        .map(|i| ((i * 37 + 11) % 200) as u16)
        .collect();
    group.bench_function("gram_upper_u64_512x32", |b| {
        b.iter(|| gram_upper_u64(black_box(&data), cols))
    });
    group.bench_function("gram_upper_f64_512x32", |b| {
        b.iter(|| gram_upper_f64(black_box(&data), cols))
    });
    group.bench_function("gram_upper_f64_simd_512x32", |b| {
        b.iter(|| gram_upper_f64_simd(black_box(&data), cols))
    });
    group.bench_function("gram_upper_ozaki_ii_512x32", |b| {
        b.iter(|| gram_upper_ozaki_ii(black_box(&data), cols).unwrap())
    });

    let xs: Vec<f64> = (1..=1024).map(|i| (i as f64) * 0.0173).collect();
    group.bench_function("ln_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += ln_certified(x);
            }
            s
        })
    });
    let mut out_ln = vec![0.0_f64; xs.len()];
    group.bench_function("ln_certified_slice_1024", |b| {
        b.iter(|| ln_certified_slice(black_box(&xs), black_box(&mut out_ln)))
    });
    group.bench_function("ln_fast_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += ln_fast(x);
            }
            s
        })
    });
    group.bench_function("ln_fast_slice_1024", |b| {
        b.iter(|| ln_fast_slice(black_box(&xs), black_box(&mut out_ln)))
    });
    group.bench_function("std_ln_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += x.ln();
            }
            s
        })
    });
    group.bench_function("exp_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += exp_certified(x * 0.05);
            }
            s
        })
    });
    group.bench_function("std_exp_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += (x * 0.05).exp();
            }
            s
        })
    });
    group.bench_function("expm1_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += expm1_certified(x * 0.01);
            }
            s
        })
    });
    group.bench_function("atan_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += atan_certified(x * 0.1);
            }
            s
        })
    });
    group.bench_function("std_atan_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += (x * 0.1).atan();
            }
            s
        })
    });
    group.bench_function("erfcx_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += erfcx_certified(x * 0.2);
            }
            s
        })
    });
    group.bench_function("erfc_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += erfc_certified(x * 0.2);
            }
            s
        })
    });
    group.bench_function("erf_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += erf_certified(x * 0.04);
            }
            s
        })
    });
    group.bench_function("lambert_w0_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += lambert_w0_certified(x * 0.1 - 0.35);
            }
            s
        })
    });
    group.bench_function("lambert_wm1_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += lambert_wm1_certified(-0.001 - (x * 0.003).min(0.35));
            }
            s
        })
    });
    group.bench_function("phi1_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += phi1_certified(x * 0.04 - 0.2);
            }
            s
        })
    });
    group.bench_function("phi2_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += phi2_certified(x * 0.04 - 0.2);
            }
            s
        })
    });
    group.bench_function("sinpi_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += sinpi_certified(x * 0.13);
            }
            s
        })
    });
    group.bench_function("cospi_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += cospi_certified(x * 0.13);
            }
            s
        })
    });
    group.bench_function("log_sum_exp_certified_1024", |b| {
        b.iter(|| log_sum_exp_certified(black_box(&xs)))
    });
    let xs_erfcx: Vec<f64> = xs.iter().map(|&x| x * 0.2).collect();
    let xs_exp: Vec<f64> = xs.iter().map(|&x| x * 0.05).collect();
    let xs_phi: Vec<f64> = xs.iter().map(|&x| (x * 0.025).min(0.49) - 0.25).collect();
    let xs_trig: Vec<f64> = xs.iter().map(|&x| x * 0.13).collect();
    let mut out_batch = vec![0.0_f64; 1024];
    group.bench_function("erfcx_certified_slice_1024", |b| {
        b.iter(|| erfcx_certified_slice(black_box(&xs_erfcx), black_box(&mut out_batch)))
    });
    group.bench_function("exp_certified_slice_1024", |b| {
        b.iter(|| exp_certified_slice(black_box(&xs_exp), black_box(&mut out_batch)))
    });
    group.bench_function("phi1_certified_slice_1024", |b| {
        b.iter(|| phi1_certified_slice(black_box(&xs_phi), black_box(&mut out_batch)))
    });
    group.bench_function("phi2_certified_slice_1024", |b| {
        b.iter(|| phi2_certified_slice(black_box(&xs_phi), black_box(&mut out_batch)))
    });
    group.bench_function("sinpi_certified_slice_1024", |b| {
        b.iter(|| sinpi_certified_slice(black_box(&xs_trig), black_box(&mut out_batch)))
    });
    group.bench_function("cospi_certified_slice_1024", |b| {
        b.iter(|| cospi_certified_slice(black_box(&xs_trig), black_box(&mut out_batch)))
    });
    group.finish();
}

/// Each elementary function beside the one of the Rust standard library, on 1024 arguments of
/// an interval. The library has no error function.
fn bench_beside_std(c: &mut Criterion) {
    type Function = fn(f64) -> f64;
    type Slice = fn(&[f64], &mut [f64]);
    type Case = (
        &'static str,
        (f64, f64),
        Option<Function>,
        Function,
        Option<Slice>,
    );
    type OfTwo = fn(f64, f64) -> f64;
    let cases: [Case; 19] = [
        (
            "exp",
            (-30.0, 30.0),
            Some(f64::exp),
            rg::exp_certified,
            Some(rg::exp_certified_slice),
        ),
        (
            "expm1",
            (-4.0, 4.0),
            Some(f64::exp_m1),
            rg::expm1_certified,
            Some(rg::expm1_certified_slice),
        ),
        (
            "ln",
            (1e-6, 1e6),
            Some(f64::ln),
            rg::ln_certified,
            Some(rg::ln_certified_slice),
        ),
        (
            "ln1p",
            (-0.9, 4.0),
            Some(f64::ln_1p),
            rg::ln1p_certified,
            Some(rg::ln1p_certified_slice),
        ),
        (
            "atan",
            (-10.0, 10.0),
            Some(f64::atan),
            rg::atan_certified,
            Some(rg::atan_certified_slice),
        ),
        (
            "sin",
            (-10.0, 10.0),
            Some(f64::sin),
            rg::sin_certified,
            Some(rg::sin_certified_slice),
        ),
        (
            "cos",
            (-10.0, 10.0),
            Some(f64::cos),
            rg::cos_certified,
            Some(rg::cos_certified_slice),
        ),
        (
            "tan",
            (-10.0, 10.0),
            Some(f64::tan),
            rg::tan_certified,
            None,
        ),
        (
            "asin",
            (-1.0, 1.0),
            Some(f64::asin),
            rg::asin_certified,
            Some(rg::asin_certified_slice),
        ),
        (
            "acos",
            (-1.0, 1.0),
            Some(f64::acos),
            rg::acos_certified,
            Some(rg::acos_certified_slice),
        ),
        (
            "sinh",
            (-4.0, 4.0),
            Some(f64::sinh),
            rg::sinh_certified,
            Some(rg::sinh_certified_slice),
        ),
        (
            "cosh",
            (-4.0, 4.0),
            Some(f64::cosh),
            rg::cosh_certified,
            Some(rg::cosh_certified_slice),
        ),
        (
            "tanh",
            (-4.0, 4.0),
            Some(f64::tanh),
            rg::tanh_certified,
            Some(rg::tanh_certified_slice),
        ),
        (
            "asinh",
            (-10.0, 10.0),
            Some(f64::asinh),
            rg::asinh_certified,
            None,
        ),
        (
            "acosh",
            (1.0, 10.0),
            Some(f64::acosh),
            rg::acosh_certified,
            None,
        ),
        (
            "atanh",
            (-0.95, 0.95),
            Some(f64::atanh),
            rg::atanh_certified,
            None,
        ),
        (
            "cbrt",
            (-10.0, 10.0),
            Some(f64::cbrt),
            rg::cbrt_certified,
            None,
        ),
        (
            "erf",
            (-3.0, 3.0),
            None,
            rg::erf_certified,
            Some(rg::erf_certified_slice),
        ),
        (
            "erfc",
            (-2.0, 10.0),
            None,
            rg::erfc_certified,
            Some(rg::erfc_certified_slice),
        ),
    ];
    let mut group = c.benchmark_group("beside_std");
    group.throughput(Throughput::Elements(1024));
    let mut out = vec![0.0_f64; 1024];
    // Multiples of an irrational step, wrapped into the interval. The steps of a pair fill
    // the rectangle.
    let points = |step: f64, (lo, hi): (f64, f64)| -> Vec<f64> {
        (0..1024)
            .map(|i| lo + (hi - lo) * (f64::from(i) * step).fract())
            .collect()
    };
    for (name, interval, std, certified, slice) in cases {
        let xs = points(0.618_033_988_749_894_9, interval);
        for (kind, f) in [("std", std), ("certified", Some(certified))] {
            let Some(f) = f else { continue };
            group.bench_function(BenchmarkId::new(name, kind), |b| {
                b.iter(|| black_box(&xs).iter().map(|&x| f(x)).sum::<f64>())
            });
        }
        if let Some(slice) = slice {
            group.bench_function(BenchmarkId::new(name, "slice"), |b| {
                b.iter(|| slice(black_box(&xs), black_box(&mut out)))
            });
        }
    }
    let xs = points(0.754_877_666_246_692_7, (0.1, 10.0));
    let ys = points(0.569_840_290_998_053_2, (-3.0, 3.0));
    let pairs: [(&str, OfTwo, OfTwo); 2] = [
        ("pow", f64::powf, rg::pow_certified),
        ("hypot", f64::hypot, rg::hypot_certified),
    ];
    for (name, std, certified) in pairs {
        for (kind, f) in [("std", std), ("certified", certified)] {
            group.bench_function(BenchmarkId::new(name, kind), |b| {
                b.iter(|| {
                    let (xs, ys) = (black_box(&xs), black_box(&ys));
                    xs.iter().zip(ys).map(|(&x, &y)| f(x, y)).sum::<f64>()
                })
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_beside_std,
    bench_sum_and_dot,
    bench_double_double,
    bench_gemm_and_ozaki,
    bench_gram_and_elem
);
criterion_main!(benches);

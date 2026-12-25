// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Memory walks and grid layouts at working sets inside L1, L2, and L3 and
//! beyond L3.
//!
//! Each row is 31 samples. The columns are the median time, the 5th and 95th
//! percentiles, and the achieved bytes per second of the median.
//!
//! Run with feature par:
//! cargo bench -p rgsafemath-core --features par --bench walk_layout_bench

use rgsafemath_core::{
    Boundary, GridLayout, GridNeighbors, GridOrder, HardwareTopology, MemoryWalk, PrefetchDistance,
    StencilBody, StencilMemory, StencilOptions, StencilThreads, VectorLayout, WalkOptions,
    dot_plain_masked, dot_plain_simd, dot_plain_unguarded3, dot_plain_walk, norm2_plain,
    norm2_plain_masked, norm2_plain_unguarded3, norm2_plain_walk,
};
use std::hint::black_box;
use std::time::Instant;

const SAMPLES: usize = 31;

fn sample_vec(n: usize, phase: f64) -> Vec<f64> {
    (0..n)
        .map(|i| ((i as f64) * 0.37 + phase).sin() * 0.5 + 0.25)
        .collect()
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let last = sorted.len() - 1;
    let pos = q * last as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(last);
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Time f over 31 samples. Each sample repeats f until it lasts about 2 ms.
fn measure<F: FnMut() -> f64>(mut f: F) -> [f64; SAMPLES] {
    let mut reps = 1usize;
    loop {
        let t = Instant::now();
        for _ in 0..reps {
            black_box(f());
        }
        if t.elapsed().as_secs_f64() > 0.002 || reps >= 1 << 20 {
            break;
        }
        reps *= 2;
    }
    let mut out = [0.0; SAMPLES];
    for slot in out.iter_mut() {
        let t = Instant::now();
        for _ in 0..reps {
            black_box(f());
        }
        *slot = t.elapsed().as_secs_f64() / reps as f64;
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap());
    out
}

fn report(name: &str, regime: &str, threads: usize, bytes: usize, times: &[f64; SAMPLES]) {
    let med = percentile(times, 0.5);
    let p5 = percentile(times, 0.05);
    let p95 = percentile(times, 0.95);
    let bw = bytes as f64 / med;
    println!(
        "{name},{regime},{threads},{bytes},{:.3},{:.3},{:.3},{:.3}",
        med * 1e9,
        p5 * 1e9,
        p95 * 1e9,
        bw / 1e9
    );
}

fn regimes() -> Vec<(&'static str, usize)> {
    let topo = HardwareTopology::detect();
    let l1 = if topo.l1d_bytes == 0 {
        32 * 1024
    } else {
        topo.l1d_bytes
    };
    let l2 = if topo.l2_bytes == 0 {
        256 * 1024
    } else {
        topo.l2_bytes
    };
    let l3 = if topo.l3_bytes == 0 {
        8 * 1024 * 1024
    } else {
        topo.l3_bytes
    };
    vec![
        ("l1", (l1 / 4).max(1024)),
        ("l2", (l2 / 2).max(l1)),
        ("l3", (l3 / 2).max(l2)),
        ("dram", l3.saturating_mul(4)),
    ]
}

fn walks() -> [(&'static str, MemoryWalk); 7] {
    [
        ("serial", MemoryWalk::Serial),
        ("prefetch", MemoryWalk::Prefetch),
        ("parallel", MemoryWalk::Parallel),
        ("parallel_prefetch", MemoryWalk::ParallelPrefetch),
        ("l1_blocked", MemoryWalk::L1Blocked),
        ("streaming", MemoryWalk::Streaming),
        ("parallel_streaming", MemoryWalk::ParallelStreaming),
    ]
}

fn orders() -> [(&'static str, GridOrder); 5] {
    [
        ("row_major", GridOrder::RowMajor),
        ("morton", GridOrder::Morton),
        ("hilbert", GridOrder::Hilbert),
        ("peano", GridOrder::Peano),
        ("blocked", GridOrder::Blocked),
    ]
}

fn vectors() -> [(&'static str, VectorLayout); 3] {
    [
        ("scalar", VectorLayout::Scalar),
        ("aos", VectorLayout::AoS),
        ("soa", VectorLayout::SoA),
    ]
}

fn with_threads<F: FnMut() + Send>(threads: usize, f: F) {
    #[cfg(feature = "par")]
    {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(f);
    }
    #[cfg(not(feature = "par"))]
    {
        let _ = threads;
        let mut f = f;
        f();
    }
}

fn bench_walks(threads: usize) {
    for (regime, budget) in regimes() {
        let n = (budget / 8).max(8);
        let x = sample_vec(n, 0.0);
        let y = sample_vec(n, 1.0);
        let times = measure(|| norm2_plain(black_box(&x)));
        report("norm2_plain", regime, threads, n * 8, &times);
        let times = measure(|| dot_plain_simd(black_box(&x), black_box(&y)));
        report("dot_plain_simd", regime, threads, n * 16, &times);
        for (label, walk) in walks() {
            let opts = WalkOptions {
                walk,
                prefetch: PrefetchDistance::Profile,
                parallel_threshold: 0,
                ..WalkOptions::default()
            };
            let times = measure(|| norm2_plain_walk(black_box(&x), opts));
            report(
                &format!("norm2_plain_walk_{label}"),
                regime,
                threads,
                n * 8,
                &times,
            );
            let times = measure(|| dot_plain_walk(black_box(&x), black_box(&y), opts));
            report(
                &format!("dot_plain_walk_{label}"),
                regime,
                threads,
                n * 16,
                &times,
            );
            if matches!(walk, MemoryWalk::Prefetch | MemoryWalk::ParallelPrefetch) {
                let explicit = WalkOptions {
                    prefetch: PrefetchDistance::Bytes(512),
                    ..opts
                };
                let times = measure(|| norm2_plain_walk(black_box(&x), explicit));
                report(
                    &format!("norm2_plain_walk_{label}_512B"),
                    regime,
                    threads,
                    n * 8,
                    &times,
                );
            }
        }
    }
}

fn bench_short(threads: usize) {
    for n in [3usize, 9, 13, 15, 17, 21, 23, 25, 31] {
        let x = sample_vec(n, 0.0);
        let y = sample_vec(n, 1.0);
        let regime = format!("n{n}");
        let times = measure(|| norm2_plain(black_box(&x)));
        report("norm2_plain", &regime, threads, n * 8, &times);
        let times = measure(|| dot_plain_simd(black_box(&x), black_box(&y)));
        report("dot_plain_simd", &regime, threads, n * 16, &times);
        let times = measure(|| norm2_plain_masked(black_box(&x)));
        report("norm2_plain_masked", &regime, threads, n * 8, &times);
        let times = measure(|| dot_plain_masked(black_box(&x), black_box(&y)));
        report("dot_plain_masked", &regime, threads, n * 16, &times);
        if n == 3 {
            let times = measure(|| {
                let v = black_box(&x);
                norm2_plain_unguarded3([v[0], v[1], v[2]])
            });
            report("norm2_plain_unguarded3", &regime, threads, n * 8, &times);
            let times = measure(|| {
                let a = black_box(&x);
                let b = black_box(&y);
                dot_plain_unguarded3([a[0], a[1], a[2]], [b[0], b[1], b[2]])
            });
            report("dot_plain_unguarded3", &regime, threads, n * 16, &times);
        }
    }
}

fn side_for(budget: usize, dim: usize, comps: usize) -> u64 {
    let cells = (budget / (8 * comps)).max(8) as f64;
    let side = cells.powf(1.0 / dim as f64).round() as u64;
    side.max(3)
}

fn bench_layouts(threads: usize, parallel: bool) {
    for (regime, budget) in regimes() {
        for dim in [2usize, 3] {
            for (vlabel, vector) in vectors() {
                let comps = vector.components();
                let side = side_for(budget / 2, dim, comps);
                let extent = if dim == 2 {
                    [side, side, 1]
                } else {
                    [side, side, side]
                };
                for (olabel, order) in orders() {
                    let g = GridLayout::new(dim as u32, extent, order, [0, 0, 0], vector).unwrap();
                    let stored = g.scalars().unwrap();
                    let row = (side as usize).pow(dim as u32) * comps;
                    let src = sample_vec(row, 0.0);
                    let mut input = vec![0.0; stored];
                    assert!(g.from_row_major(&src, &mut input));
                    let mut output = vec![0.0; stored];
                    if !parallel {
                        let nb = GridNeighbors::new(g, Boundary::Periodic).unwrap();
                        for (blabel, body) in [
                            ("decode", StencilBody::Decode),
                            ("strided", StencilBody::Strided),
                            ("strided_simd", StencilBody::StridedSimd),
                            ("table", StencilBody::Table),
                            ("table_simd", StencilBody::TableSimd),
                            ("runs", StencilBody::Runs),
                            ("pairwise", StencilBody::Pairwise),
                            ("fused", StencilBody::Fused),
                        ] {
                            let mut opts = StencilOptions::new(body);
                            if threads > 1 {
                                opts.threads = StencilThreads::Parallel;
                            }
                            let times = measure(|| {
                                assert!(g.stencil_with(
                                    black_box(&input),
                                    black_box(&mut output),
                                    Boundary::Periodic,
                                    opts,
                                ));
                                output[0]
                            });
                            let name = format!("stencil_body_{blabel}_{dim}d_{olabel}_{vlabel}");
                            report(&name, regime, threads, stored * 16, &times);
                            if matches!(
                                body,
                                StencilBody::Table | StencilBody::TableSimd | StencilBody::Runs
                            ) {
                                let times = measure(|| {
                                    assert!(nb.stencil_with(
                                        black_box(&input),
                                        black_box(&mut output),
                                        opts,
                                    ));
                                    output[0]
                                });
                                let name =
                                    format!("stencil_prepared_{blabel}_{dim}d_{olabel}_{vlabel}");
                                report(&name, regime, threads, stored * 16, &times);
                            }
                            if body == StencilBody::StridedSimd {
                                for (mlabel, memory) in [
                                    ("prefetch", StencilMemory::Prefetch),
                                    ("streaming", StencilMemory::Streaming),
                                ] {
                                    let mut mopts = opts;
                                    mopts.memory = memory;
                                    let times = measure(|| {
                                        assert!(g.stencil_with(
                                            black_box(&input),
                                            black_box(&mut output),
                                            Boundary::Periodic,
                                            mopts,
                                        ));
                                        output[0]
                                    });
                                    let name =
                                        format!("stencil_memory_{mlabel}_{dim}d_{olabel}_{vlabel}");
                                    report(&name, regime, threads, stored * 16, &times);
                                }
                            }
                        }
                    }
                    let times = measure(|| {
                        if parallel {
                            assert!(g.stencil_parallel(
                                black_box(&input),
                                black_box(&mut output),
                                Boundary::Periodic,
                            ));
                        } else {
                            assert!(g.stencil(
                                black_box(&input),
                                black_box(&mut output),
                                Boundary::Periodic,
                            ));
                        }
                        output[0]
                    });
                    if !parallel {
                        let nb = GridNeighbors::new(g, Boundary::Periodic).unwrap();
                        let times = measure(|| {
                            assert!(nb.stencil(black_box(&input), black_box(&mut output)));
                            output[0]
                        });
                        let name = format!("stencil_prepared_{dim}d_{olabel}_{vlabel}");
                        report(&name, regime, threads, stored * 16, &times);
                    }
                    let kind = if parallel {
                        "stencil_parallel"
                    } else {
                        "stencil"
                    };
                    let name = format!("{kind}_{dim}d_{olabel}_{vlabel}");
                    report(&name, regime, threads, stored * 16, &times);
                }
            }
        }
    }
}

fn main() {
    println!("kernel,regime,threads,bytes,median_ns,p05_ns,p95_ns,gb_per_s");
    let many = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(2);
    for threads in [1usize, many] {
        with_threads(threads, || {
            bench_short(threads);
            bench_walks(threads);
            bench_layouts(threads, false);
            if threads > 1 {
                bench_layouts(threads, true);
            }
        });
    }
}

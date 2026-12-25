// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Self-check for the binary128 path, and a short timing with `--bench`.

use std::time::Instant;

use rgsafemath_core::binary128::{Acc, Binary128, Binary128Opts, add_slice, dot, gemm, sqrt_slice};

fn main() {
    let tenth = Binary128::parse("0.1").expect("0.1");
    assert_eq!(tenth.lo, 0x9999_9999_9999_999a);
    assert_eq!(tenth.hi, 0x3ffb_9999_9999_9999);
    let three = Binary128::ONE.fma(Binary128::TWO, Binary128::ONE);
    assert_eq!(three, Binary128::from_f64(3.0));
    println!("binary128 self-check passed");
    if std::env::args().any(|arg| arg == "--bench") {
        bench();
    }
}

fn bench() {
    let count = std::env::var("BENCH_THREADS")
        .ok()
        .and_then(|text| text.parse::<u32>().ok())
        .unwrap_or(1);
    for n in [512usize, 16384, 1_000_000] {
        let (x, y) = unit_pair(n, 21);
        let mut plain = Binary128Opts::correct();
        plain.threads = count;
        let mut repro = plain;
        repro.accumulate = Acc::Reproducible as u32;
        let plain_s = median_dot(&x, &y, plain);
        let repro_s = median_dot(&x, &y, repro);
        println!(
            "dot threads {count} n {n} median {plain_s:.9} s  {:.2} ns/elem",
            plain_s / n as f64 * 1e9
        );
        println!(
            "repro threads {count} n {n} median {repro_s:.9} s  {:.2} ns/elem",
            repro_s / n as f64 * 1e9
        );
        let add_s = median_add(&x, &y, plain);
        println!(
            "add threads {count} n {n} median {add_s:.9} s  {:.2} ns/elem",
            add_s / n as f64 * 1e9
        );
        let (mx, my) = mixed_pair(n, 21);
        let mixed_s = median_dot(&mx, &my, plain);
        let mixed_r = median_dot(&mx, &my, repro);
        println!(
            "dot-mixed threads {count} n {n} median {mixed_s:.9} s  {:.2} ns/elem",
            mixed_s / n as f64 * 1e9
        );
        println!(
            "repro-mixed threads {count} n {n} median {mixed_r:.9} s  {:.2} ns/elem",
            mixed_r / n as f64 * 1e9
        );
    }
    for n in [512usize, 16384] {
        let normals = unit_vec(n, 4);
        let subs = subnormal_vec(n, 9);
        let sqrt_n = median_sqrt(&normals, plain_opts(count));
        let sqrt_s = median_sqrt(&subs, plain_opts(count));
        println!(
            "sqrt-normal threads {count} n {n} median {sqrt_n:.9} s  {:.2} ns/elem",
            sqrt_n / n as f64 * 1e9
        );
        println!(
            "sqrt-subnormal threads {count} n {n} median {sqrt_s:.9} s  {:.2} ns/elem",
            sqrt_s / n as f64 * 1e9
        );
        let (fx, fy) = full_pair(n, 21);
        let full_r = median_dot(&fx, &fy, repro_opts(count));
        println!(
            "repro-full threads {count} n {n} median {full_r:.9} s  {:.2} ns/elem  bits {:016x}:{:016x}",
            full_r / n as f64 * 1e9,
            dot(&fx, &fy, repro_opts(count)).hi,
            dot(&fx, &fy, repro_opts(count)).lo
        );
    }
    for n in [32usize, 64, 128] {
        let (a, b) = unit_pair(n * n, 31);
        let mut c = vec![Binary128::ZERO; n * n];
        let flops = (n * n * n) as f64;
        let mut opts = Binary128Opts::correct();
        opts.threads = count;
        let seconds = median_gemm(&a, &b, &mut c, n, opts);
        println!(
            "gemm threads {count} n {n} median {seconds:.9} s  {:.2} ns/fma",
            seconds / flops * 1e9
        );
        let (ma, mb) = mixed_pair(n * n, 31);
        let mixed = median_gemm(&ma, &mb, &mut c, n, opts);
        println!(
            "gemm-mixed threads {count} n {n} median {mixed:.9} s  {:.2} ns/fma",
            mixed / flops * 1e9
        );
        let mut repro = opts;
        repro.accumulate = Acc::Reproducible as u32;
        let repro_s = median_gemm(&a, &b, &mut c, n, repro);
        println!(
            "gemm-repro threads {count} n {n} median {repro_s:.9} s  {:.2} ns/fma",
            repro_s / flops * 1e9
        );
        let repro_m = median_gemm(&ma, &mb, &mut c, n, repro);
        println!(
            "gemm-repro-mixed threads {count} n {n} median {repro_m:.9} s  {:.2} ns/fma  bits {:016x}:{:016x}",
            repro_m / flops * 1e9,
            c[0].hi,
            c[0].lo
        );
        let (fa, fb) = full_pair(n * n, 31);
        let repro_f = median_gemm(&fa, &fb, &mut c, n, repro);
        println!(
            "gemm-repro-full threads {count} n {n} median {repro_f:.9} s  {:.2} ns/fma  bits {:016x}:{:016x}",
            repro_f / flops * 1e9,
            c[0].hi,
            c[0].lo
        );
    }
}

fn plain_opts(threads: u32) -> Binary128Opts {
    let mut opts = Binary128Opts::correct();
    opts.threads = threads;
    opts
}

fn repro_opts(threads: u32) -> Binary128Opts {
    let mut opts = plain_opts(threads);
    opts.accumulate = Acc::Reproducible as u32;
    opts
}

fn median_sqrt(x: &[Binary128], opts: Binary128Opts) -> f64 {
    let mut out = vec![Binary128::ZERO; x.len()];
    for _ in 0..2 {
        sqrt_slice(x, &mut out, opts).unwrap();
        std::hint::black_box(&out[0]);
    }
    let mut samples = Vec::with_capacity(31);
    for _ in 0..31 {
        let start = Instant::now();
        sqrt_slice(x, &mut out, opts).unwrap();
        std::hint::black_box(&out[0]);
        samples.push(start.elapsed().as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[15]
}

fn unit_vec(n: usize, seed: u64) -> Vec<Binary128> {
    unit_pair(n, seed).0
}

fn subnormal_vec(n: usize, seed: u64) -> Vec<Binary128> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            Binary128::from_bits(state | 1, 0)
        })
        .collect()
}

fn full_pair(n: usize, seed: u64) -> (Vec<Binary128>, Vec<Binary128>) {
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let field = 1 + ((i as u64).wrapping_mul(17).wrapping_add(seed) % 0x7ffd);
        let hi = (field << 48) | (seed.wrapping_add(i as u64) & 0x0000_ffff_ffff_ffff);
        x.push(Binary128::from_bits(seed.wrapping_add(i as u64), hi));
        let field = 1 + ((i as u64).wrapping_mul(29).wrapping_add(seed) % 0x7ffd);
        let hi =
            (field << 48) | (seed.wrapping_mul(3).wrapping_add(i as u64) & 0x0000_ffff_ffff_fffe);
        y.push(Binary128::from_bits(i as u64, hi));
    }
    (x, y)
}

fn median_dot(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> f64 {
    for _ in 0..2 {
        std::hint::black_box(dot(x, y, opts));
    }
    let mut samples = Vec::with_capacity(31);
    for _ in 0..31 {
        let start = Instant::now();
        std::hint::black_box(dot(x, y, opts));
        samples.push(start.elapsed().as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[15]
}

fn median_add(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> f64 {
    let mut out = vec![Binary128::ZERO; x.len()];
    for _ in 0..2 {
        add_slice(x, y, &mut out, opts).unwrap();
        std::hint::black_box(&out[0]);
    }
    let mut samples = Vec::with_capacity(31);
    for _ in 0..31 {
        let start = Instant::now();
        add_slice(x, y, &mut out, opts).unwrap();
        std::hint::black_box(&out[0]);
        samples.push(start.elapsed().as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[15]
}

fn median_gemm(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    n: usize,
    opts: Binary128Opts,
) -> f64 {
    for _ in 0..2 {
        gemm(a, b, c, n, n, n, opts).unwrap();
    }
    let mut samples = Vec::with_capacity(31);
    for _ in 0..31 {
        let start = Instant::now();
        gemm(a, b, c, n, n, n, opts).unwrap();
        std::hint::black_box(&c[0]);
        samples.push(start.elapsed().as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[15]
}

fn unit_pair(n: usize, seed: u64) -> (Vec<Binary128>, Vec<Binary128>) {
    let mut state = seed;
    let mut one = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        Binary128::from_bits(
            state,
            0x3fff_0000_0000_0000 | (state & 0x0000_ffff_ffff_ffff),
        )
    };
    let x = (0..n).map(|_| one()).collect();
    let y = (0..n).map(|_| one()).collect();
    (x, y)
}

fn mixed_pair(n: usize, seed: u64) -> (Vec<Binary128>, Vec<Binary128>) {
    let mut state = seed;
    let mut one = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let exp = 0x3ff0 + ((state >> 17) % 32);
        let sign = (state >> 9) & 1;
        let hi = (sign << 63) | (exp << 48) | (state & 0x0000_ffff_ffff_ffff);
        Binary128::from_bits(state, hi)
    };
    let x = (0..n).map(|_| one()).collect();
    let y = (0..n).map(|_| one()).collect();
    (x, y)
}

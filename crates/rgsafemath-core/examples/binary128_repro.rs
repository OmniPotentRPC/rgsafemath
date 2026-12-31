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
    recorded_bits();
    if std::env::args().any(|arg| arg == "--bench") {
        bench();
    }
}

/// In-tree narrow and mixed dots, length 16384.
/// Plain and reproducible accumulation differ in the low limb.
/// A reproducible dot does not change when four threads are requested.
fn recorded_bits() {
    let (x, y) = narrow_pair(16_384, 3, 9);
    let plain = dot(&x, &y, plain_opts(1));
    let repro = dot(&x, &y, repro_opts(1));
    let repro4 = dot(&x, &y, repro_opts(4));
    assert_eq!(
        (plain.hi, plain.lo),
        (0x4020_63a3_1587_b9cf, 0xe3a7_671f_3b3d_d1b3)
    );
    assert_eq!(
        (repro.hi, repro.lo),
        (0x4020_63a3_1587_b9cf, 0xe3a7_671f_3b3d_d1d8)
    );
    assert_eq!(repro4, repro);
    let (x, y) = mixed_pair(16_384, 21);
    let plain = dot(&x, &y, plain_opts(1));
    let repro = dot(&x, &y, repro_opts(1));
    let repro4 = dot(&x, &y, repro_opts(4));
    println!(
        "mixed seed 21 n 16384 bits {:016x}:{:016x}",
        repro.hi, repro.lo
    );
    assert_eq!(
        (plain.hi, plain.lo),
        (0x4025_f4c1_ae44_c5b6, 0x3134_9727_23b4_c50d)
    );
    assert_eq!(
        (repro.hi, repro.lo),
        (0x4025_f4c1_ae44_c5b6, 0x3134_9727_23b4_c51d)
    );
    assert_eq!(repro4, repro);
}

fn narrow_pair(n: usize, salt_x: u64, salt_y: u64) -> (Vec<Binary128>, Vec<Binary128>) {
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let sx = salt_x.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let sy = salt_y.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let fx = 0x3ff0 + ((sx >> 17) & 31);
        let fy = 0x3ff0 + ((sy >> 17) & 31);
        x.push(Binary128::from_bits(
            sx,
            ((sx & 4) << 61) | (fx << 48) | (sx & 0x0000_ffff_ffff_ffff),
        ));
        y.push(Binary128::from_bits(
            sy,
            ((sy & 4) << 61) | (fy << 48) | (sy & 0x0000_ffff_ffff_ffff),
        ));
    }
    (x, y)
}

fn bench() {
    let count = std::env::var("BENCH_THREADS")
        .ok()
        .and_then(|text| text.parse::<u32>().ok())
        .unwrap_or(1);
    // Feature `par` is what lets `BENCH_THREADS` leave the caller.
    // Build with `--features par` to time that request.
    // Built-in floors in `sched`: 4096 for a square root and a reduction,
    // 32768 for an elementwise slice. Below `threads * floor` the call stays
    // on the caller. `share` 0 selects those floors.
    if !cfg!(feature = "par") && count > 1 {
        println!("feature par is off, so requested {count} stays on the caller");
    }
    for n in [512usize, 16384, 1_000_000] {
        let (x, y) = unit_pair(n, 21);
        let mut plain = Binary128Opts::correct();
        plain.threads = count;
        let mut repro = plain;
        repro.accumulate = Acc::Reproducible as u32;
        let plain_s = median_dot(&x, &y, plain);
        let repro_s = median_dot(&x, &y, repro);
        println!(
            "dot requested {count} workers {} n {n} median {plain_s:.9} s  {:.2} ns/elem",
            workers(count, n, 4096),
            plain_s / n as f64 * 1e9
        );
        println!(
            "repro requested {count} workers {} n {n} median {repro_s:.9} s  {:.2} ns/elem",
            workers(count, n, 4096),
            repro_s / n as f64 * 1e9
        );
        let add_s = median_add(&x, &y, plain);
        println!(
            "add requested {count} workers {} n {n} median {add_s:.9} s  {:.2} ns/elem",
            workers(count, n, 32_768),
            add_s / n as f64 * 1e9
        );
        let (mx, my) = mixed_pair(n, 21);
        let mixed_s = median_dot(&mx, &my, plain);
        let mixed_r = median_dot(&mx, &my, repro);
        println!(
            "dot-mixed requested {count} workers {} n {n} median {mixed_s:.9} s  {:.2} ns/elem",
            workers(count, n, 4096),
            mixed_s / n as f64 * 1e9
        );
        println!(
            "repro-mixed requested {count} workers {} n {n} median {mixed_r:.9} s  {:.2} ns/elem",
            workers(count, n, 4096),
            mixed_r / n as f64 * 1e9
        );
    }
    for n in [512usize, 16384] {
        let normals = unit_vec(n, 4);
        let subs = subnormal_vec(n, 9);
        let sqrt_n = median_sqrt(&normals, plain_opts(count));
        let sqrt_s = median_sqrt(&subs, plain_opts(count));
        println!(
            "sqrt-normal requested {count} workers {} n {n} median {sqrt_n:.9} s  {:.2} ns/elem",
            workers(count, n, 4096),
            sqrt_n / n as f64 * 1e9
        );
        println!(
            "sqrt-subnormal requested {count} workers {} n {n} median {sqrt_s:.9} s  {:.2} ns/elem",
            workers(count, n, 4096),
            sqrt_s / n as f64 * 1e9
        );
        let (fx, fy) = full_pair(n, 21);
        let full_r = median_dot(&fx, &fy, repro_opts(count));
        let full_bits = dot(&fx, &fy, repro_opts(count));
        println!(
            "repro-full requested {count} workers {} n {n} median {full_r:.9} s  {:.2} ns/elem  bits {:016x}:{:016x}",
            workers(count, n, 4096),
            full_r / n as f64 * 1e9,
            full_bits.hi,
            full_bits.lo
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
            "gemm requested {count} workers {} n {n} median {seconds:.9} s  {:.2} ns/fma",
            row_workers(count, n),
            seconds / flops * 1e9
        );
        let (ma, mb) = mixed_pair(n * n, 31);
        let mixed = median_gemm(&ma, &mb, &mut c, n, opts);
        println!(
            "gemm-mixed requested {count} workers {} n {n} median {mixed:.9} s  {:.2} ns/fma",
            row_workers(count, n),
            mixed / flops * 1e9
        );
        let mut repro = opts;
        repro.accumulate = Acc::Reproducible as u32;
        let repro_s = median_gemm(&a, &b, &mut c, n, repro);
        println!(
            "gemm-repro requested {count} workers {} n {n} median {repro_s:.9} s  {:.2} ns/fma",
            row_workers(count, n),
            repro_s / flops * 1e9
        );
        let repro_m = median_gemm(&ma, &mb, &mut c, n, repro);
        println!(
            "gemm-repro-mixed requested {count} workers {} n {n} median {repro_m:.9} s  {:.2} ns/fma  bits {:016x}:{:016x}",
            row_workers(count, n),
            repro_m / flops * 1e9,
            c[0].hi,
            c[0].lo
        );
        let (fa, fb) = full_pair(n * n, 31);
        let repro_f = median_gemm(&fa, &fb, &mut c, n, repro);
        println!(
            "gemm-repro-full requested {count} workers {} n {n} median {repro_f:.9} s  {:.2} ns/fma  bits {:016x}:{:016x}",
            row_workers(count, n),
            repro_f / flops * 1e9,
            c[0].hi,
            c[0].lo
        );
    }
}

/// Workers the built-in floor actually starts. One means the caller.
/// Without feature `par` the library never leaves the caller.
fn workers(requested: u32, n: usize, floor: usize) -> u32 {
    if !cfg!(feature = "par") {
        return 1;
    }
    let threads = if requested == 0 { 1 } else { requested };
    if threads <= 1 || n < (threads as usize).saturating_mul(floor) {
        1
    } else {
        threads
    }
}

/// Matrix products split by row, with no element floor.
/// Without feature `par` the library never leaves the caller.
fn row_workers(requested: u32, rows: usize) -> u32 {
    if !cfg!(feature = "par") {
        return 1;
    }
    let threads = if requested == 0 { 1 } else { requested };
    let cap = rows.max(1) as u32;
    let threads = threads.min(cap);
    if threads <= 1 { 1 } else { threads }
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

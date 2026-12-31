// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Self-check and timing for the certified float64 norm and dot.
//!
//! The clock starts and stops around the library call.
//! A burst of calls is used when one call is shorter than the clock.
//! Pass `--bench` to time lengths in L1, in L2, at 100000, and past L3.

use std::hint::black_box;
use std::time::Instant;

use rgsafemath_core::{
    ReduceLaneSplit, ReduceOptions, ReducePrefetch, ReduceProof, ReduceShare, blue_norm2,
    blue_norm2_with, dot2, dot2_with, l1_stream_elems,
};

fn main() {
    if !recorded_bits() {
        std::process::exit(1);
    }
    if std::env::args().any(|arg| arg == "--bench") {
        bench();
    }
}

fn recorded_bits() -> bool {
    let (x, y) = fill(100_000, false);
    let (z, _) = fill(100_000, true);
    let mut ok = true;
    ok &= expect(
        "norm-positive",
        blue_norm2(&x).to_bits(),
        0x4069_74f8_151d_9abb,
    );
    ok &= expect(
        "norm-zero-third",
        blue_norm2(&z).to_bits(),
        0x4064_c903_bf23_2729,
    );
    ok &= expect(
        "dot-positive",
        dot2(&x, &y).to_bits(),
        0x40e2_1e60_a090_2de0,
    );
    if cfg!(feature = "par") {
        let opts = ReduceOptions {
            share: ReduceShare::Lanes,
            workers: 4,
            parallel_from: 0,
            ..ReduceOptions::default()
        };
        ok &= expect(
            "norm-lanes",
            blue_norm2_with(&x, opts).to_bits(),
            0x4069_74f8_151d_9abb,
        );
        ok &= expect(
            "dot-lanes",
            dot2_with(&x, &y, opts).to_bits(),
            0x40e2_1e60_a090_2de0,
        );
    }
    let dominating = ReduceOptions {
        proof: ReduceProof::Dominating,
        ..ReduceOptions::default()
    };
    ok &= expect(
        "dot-dominating",
        dot2_with(&x, &y, dominating).to_bits(),
        0x40e2_1e60_a090_2de0,
    );
    let serial_prefetch = ReduceOptions {
        prefetch_bytes: 512,
        ..ReduceOptions::default()
    };
    ok &= expect(
        "norm-serial-prefetch",
        blue_norm2_with(&x, serial_prefetch).to_bits(),
        0x4069_74f8_151d_9abb,
    );
    ok &= expect(
        "dot-serial-prefetch",
        dot2_with(&x, &y, serial_prefetch).to_bits(),
        0x40e2_1e60_a090_2de0,
    );
    ok
}

fn expect(name: &str, got: u64, want: u64) -> bool {
    let mark = if got == want { "ok" } else { "MISMATCH" };
    println!("{name} bits {got:016x} recorded {want:016x} {mark}");
    got == want
}

fn fill(n: usize, zeros: bool) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        let a = 0.1 + (i % 97) as f64 * 0.01;
        x[i] = if zeros && i % 3 == 0 { 0.0 } else { a };
        y[i] = 0.2 + (i % 89) as f64 * 0.01;
    }
    (x, y)
}

struct Row<'a> {
    place: &'a str,
    fill: &'a str,
    kind: &'a str,
    threads: u32,
    n: usize,
    samples: usize,
}

fn bench() {
    let threads = std::env::var("BENCH_THREADS")
        .ok()
        .and_then(|text| text.parse::<u32>().ok())
        .unwrap_or(1)
        .max(1);
    let (l1, l2, l3) = cache_bytes();
    println!("cache-bytes l1d {l1} l2 {l2} l3 {l3}");
    println!(
        "bench-threads {threads} feature-par {}",
        cfg!(feature = "par")
    );
    let rows = [
        ("l1", align16((l1 / 32).max(16))),
        ("l2", align16((l2 / 32).max(1024))),
        ("n100000", 100_000usize),
        ("beyond-l3", align16(l3 / 8 + 4096)),
    ];
    for (place, n) in rows {
        for zeros in [false, true] {
            let (x, y) = fill(n, zeros);
            let fill_name = if zeros { "zero-third" } else { "positive" };
            let samples = if n > 1_000_000 { 9 } else { 31 };
            let mut row = Row {
                place,
                fill: fill_name,
                kind: "serial",
                threads,
                n,
                samples,
            };
            time_norm(&x, &row, blue_norm2);
            time_dot(&x, &y, &row, dot2);
            let dominating = ReduceOptions {
                proof: ReduceProof::Dominating,
                ..ReduceOptions::default()
            };
            let serial_prefetch = ReduceOptions {
                prefetch_bytes: 512,
                ..ReduceOptions::default()
            };
            row.kind = "serial-dominating";
            time_dot(&x, &y, &row, |a, b| dot2_with(a, b, dominating));
            row.kind = "serial-prefetch";
            time_norm(&x, &row, |v| blue_norm2_with(v, serial_prefetch));
            time_dot(&x, &y, &row, |a, b| dot2_with(a, b, serial_prefetch));
            if cfg!(feature = "par") && threads > 1 {
                let lanes = ReduceOptions {
                    share: ReduceShare::Lanes,
                    workers: threads,
                    parallel_from: 0,
                    ..ReduceOptions::default()
                };
                let prefetch = ReduceOptions {
                    prefetch_bytes: 512,
                    ..lanes
                };
                let blocks = ReduceOptions {
                    share: ReduceShare::Blocks,
                    ..lanes
                };
                let blocks_l1 = ReduceOptions {
                    share: ReduceShare::Blocks,
                    block_elems: l1_stream_elems(),
                    ..lanes
                };
                let blocks_prefetch = ReduceOptions {
                    share: ReduceShare::Blocks,
                    prefetch_bytes: 512,
                    prefetch: ReducePrefetch::T0,
                    ..lanes
                };
                row.kind = "lanes";
                time_norm(&x, &row, |v| blue_norm2_with(v, lanes));
                time_dot(&x, &y, &row, |a, b| dot2_with(a, b, lanes));
                let requested = ReduceOptions {
                    lane_split: ReduceLaneSplit::Requested,
                    ..lanes
                };
                row.kind = "lanes-requested";
                time_norm(&x, &row, |v| blue_norm2_with(v, requested));
                time_dot(&x, &y, &row, |a, b| dot2_with(a, b, requested));
                row.kind = "lanes-prefetch";
                time_norm(&x, &row, |v| blue_norm2_with(v, prefetch));
                row.kind = "blocks";
                time_norm(&x, &row, |v| blue_norm2_with(v, blocks));
                time_dot(&x, &y, &row, |a, b| dot2_with(a, b, blocks));
                row.kind = "blocks-l1";
                time_norm(&x, &row, |v| blue_norm2_with(v, blocks_l1));
                time_dot(&x, &y, &row, |a, b| dot2_with(a, b, blocks_l1));
                row.kind = "blocks-prefetch";
                time_norm(&x, &row, |v| blue_norm2_with(v, blocks_prefetch));
                time_dot(&x, &y, &row, |a, b| dot2_with(a, b, blocks_prefetch));
            }
        }
    }
}

fn align16(n: usize) -> usize {
    let n = n.max(16);
    n - (n % 16)
}

fn cache_bytes() -> (usize, usize, usize) {
    let mut l1 = 32 * 1024;
    let mut l2 = 256 * 1024;
    let mut l3 = 8 * 1024 * 1024;
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpu0/cache") else {
        return (l1, l2, l3);
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let level = read_trim(&dir.join("level"));
        let kind = read_trim(&dir.join("type"));
        let bytes = parse_size(&read_trim(&dir.join("size")));
        if bytes == 0 {
            continue;
        }
        if level == "1" && kind == "Data" {
            l1 = bytes;
        } else if level == "2" && kind == "Unified" {
            l2 = bytes;
        } else if level == "3" && kind == "Unified" {
            l3 = bytes;
        }
    }
    (l1, l2, l3)
}

fn read_trim(path: &std::path::Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .trim()
        .to_string()
}

fn parse_size(text: &str) -> usize {
    if let Some(n) = text.strip_suffix('K') {
        n.parse::<usize>().unwrap_or(0) * 1024
    } else if let Some(n) = text.strip_suffix('M') {
        n.parse::<usize>().unwrap_or(0) * 1024 * 1024
    } else {
        text.parse().unwrap_or(0)
    }
}

fn time_norm(x: &[f64], row: &Row<'_>, mut call: impl FnMut(&[f64]) -> f64) {
    let mut sample = || black_box(call(x).to_bits());
    let _ = sample();
    let probe = Instant::now();
    let _ = sample();
    let burst = burst_count(probe.elapsed().as_secs_f64());
    for _ in 0..2 {
        for _ in 0..burst {
            let _ = sample();
        }
    }
    let mut got = Vec::with_capacity(row.samples);
    for _ in 0..row.samples {
        let start = Instant::now();
        for _ in 0..burst {
            let _ = sample();
        }
        got.push(start.elapsed().as_secs_f64() / burst as f64);
    }
    report("norm", row, 8, &mut got);
}

fn time_dot(x: &[f64], y: &[f64], row: &Row<'_>, mut call: impl FnMut(&[f64], &[f64]) -> f64) {
    let mut sample = || black_box(call(x, y).to_bits());
    let _ = sample();
    let probe = Instant::now();
    let _ = sample();
    let burst = burst_count(probe.elapsed().as_secs_f64());
    for _ in 0..2 {
        for _ in 0..burst {
            let _ = sample();
        }
    }
    let mut got = Vec::with_capacity(row.samples);
    for _ in 0..row.samples {
        let start = Instant::now();
        for _ in 0..burst {
            let _ = sample();
        }
        got.push(start.elapsed().as_secs_f64() / burst as f64);
    }
    report("dot", row, 16, &mut got);
}

fn burst_count(probe_s: f64) -> usize {
    if probe_s <= 0.0 {
        return 1;
    }
    let n = 0.004 / probe_s;
    if n < 1.0 {
        1
    } else if n > 100_000.0 {
        100_000
    } else {
        n.round() as usize
    }
}

fn report(op: &str, row: &Row<'_>, bytes_per: usize, got: &mut [f64]) {
    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = got[got.len() / 2];
    let ns = median / row.n as f64 * 1e9;
    let bytes_s = (row.n * bytes_per) as f64 / median;
    println!(
        "{op} {} threads {} {} {} n {} samples {} median {median:.9} s  {ns:.3} ns/elem  bytes/s {bytes_s:.3e}",
        row.kind, row.threads, row.fill, row.place, row.n, row.samples
    );
}

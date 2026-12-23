//! Compare a plain inner product with a Dekker compensated one on the same
//! Cholesky factorization. The binary is a measurement harness.

use std::env;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use std::time::Instant;

use rgsafemath_core::Sum2;

fn plain_schur(aij: f64, li: &[f64], lj: &[f64]) -> f64 {
    let mut s = aij;
    for k in 0..li.len() {
        s -= li[k] * lj[k];
    }
    s
}

fn compensated_schur(aij: f64, li: &[f64], lj: &[f64]) -> f64 {
    let mut acc = Sum2::from_value(aij);
    for k in 0..li.len() {
        acc.add_prod_dekker(-li[k], lj[k]);
    }
    acc.value()
}

fn schur(a: &[f64], l: &[f64], n: usize, i: usize, j: usize, compensated: bool) -> f64 {
    let li = &l[i * n..i * n + j];
    let lj = &l[j * n..j * n + j];
    if compensated {
        compensated_schur(a[i * n + j], li, lj)
    } else {
        plain_schur(a[i * n + j], li, lj)
    }
}

fn factor(a: &[f64], n: usize, compensated: bool) -> Result<Vec<f64>, usize> {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let s = schur(a, &l, n, j, j, compensated);
        if !(s.is_finite() && s > 0.0) {
            return Err(j);
        }
        let ljj = s.sqrt();
        l[j * n + j] = ljj;
        for i in (j + 1)..n {
            let entry = schur(a, &l, n, i, j, compensated) / ljj;
            if !entry.is_finite() {
                return Err(j);
            }
            l[i * n + j] = entry;
        }
    }
    Ok(l)
}

fn dominant(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    let mut state = 0x1234_5678_u64;
    for i in 0..n {
        for j in 0..=i {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = ((state >> 40) as i64 % 21 - 10) as f64 / 20.0;
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
        a[i * n + i] = n as f64;
    }
    a
}

fn hilbert(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = 1.0 / (i + j + 1) as f64;
        }
    }
    a
}

fn probe_hilbert(n: usize) {
    let a = hilbert(n);
    for compensated in [false, true] {
        match factor(&a, n, compensated) {
            Ok(_) => println!(
                "PROBE hilbert-{n} {} OK",
                if compensated { "compensated" } else { "plain" }
            ),
            Err(pivot) => println!(
                "PROBE hilbert-{n} {} FAIL {pivot}",
                if compensated { "compensated" } else { "plain" }
            ),
        }
    }
}

fn time_one(n: usize) {
    let a = dominant(n);
    // One untimed call loads the instruction cache. The median uses the rest.
    let reps = if n >= 200 { 11 } else { 21 };
    let _ = factor(black_box(&a), n, false);
    let _ = factor(black_box(&a), n, true);
    for compensated in [false, true] {
        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let start = Instant::now();
            let l = factor(black_box(&a), n, compensated).expect("diagonally dominant");
            black_box(l);
            samples.push(start.elapsed().as_secs_f64());
        }
        samples.sort_by(|p, q| p.partial_cmp(q).unwrap());
        let median = samples[samples.len() / 2];
        println!(
            "TIME n={n} method={} reps={reps} median_s={median:.9e}",
            if compensated { "compensated" } else { "plain" }
        );
    }
}

fn from_bits(text: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(text, 16).expect("hex"))
}

fn factor_file(path: &str, out_path: &str) {
    let reader = BufReader::new(File::open(path).expect("cases"));
    let mut lines = reader.lines();
    let mut out = File::create(out_path).expect("out");
    while let Some(line) = lines.next() {
        let line = line.expect("line");
        if !line.starts_with("CASE ") {
            continue;
        }
        let mut parts = line.split_whitespace();
        let _ = parts.next();
        let name = parts.next().expect("name");
        let n: usize = parts.next().expect("n").parse().expect("n");
        let _cond = lines.next().expect("cond").expect("cond");
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            let row = lines.next().expect("row").expect("row");
            for (j, word) in row.split_whitespace().enumerate() {
                a[i * n + j] = from_bits(word);
            }
        }
        // Skip the reference block. The scorer reads it from the case file.
        let marker = lines.next().expect("ref").expect("ref");
        if marker == "REF OK" {
            for _ in 0..n {
                let _ = lines.next();
            }
        }
        for compensated in [false, true] {
            match factor(&a, n, compensated) {
                Ok(l) => {
                    writeln!(
                        out,
                        "FACTOR {name} {} OK",
                        if compensated { "compensated" } else { "plain" }
                    )
                    .unwrap();
                    for i in 0..n {
                        for j in 0..=i {
                            write!(out, "{:016x} ", l[i * n + j].to_bits()).unwrap();
                        }
                        writeln!(out).unwrap();
                    }
                }
                Err(pivot) => {
                    writeln!(
                        out,
                        "FACTOR {name} {} FAIL {pivot}",
                        if compensated { "compensated" } else { "plain" }
                    )
                    .unwrap();
                }
            }
        }
    }
}

fn main() {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("time") => {
            for n in [3_usize, 10, 50, 200] {
                time_one(n);
            }
        }
        Some("probe") => {
            let n: usize = args.next().expect("n").parse().expect("n");
            probe_hilbert(n);
        }
        Some("factor") => {
            let cases = args.next().expect("cases");
            let out = args.next().expect("out");
            factor_file(&cases, &out);
        }
        _ => {
            eprintln!("usage: spd_inner_product time | factor CASES OUT");
            std::process::exit(2);
        }
    }
}

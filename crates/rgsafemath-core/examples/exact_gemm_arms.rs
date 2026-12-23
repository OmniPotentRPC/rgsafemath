// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Times every exact-GEMM arm over tile shapes and operand widths.
//!
//! `cargo run --release --features par --example exact_gemm_arms` prints the table that
//! `scripts/fit_dispatch_prior.py` turns into the cold-start costs of the dispatcher.
//! Times are the shortest of several runs, in nanoseconds. A product that is too wide for the
//! CRT basis has no channels, and its CRT arms are not timed.

use rgsafemath_core::{
    ExactGemmSelect, exact_gemm_dispatch_into, ldexp_f64, output_lattice_crt_gemm,
    plan_output_lattice,
};
use std::time::Instant;

const SHAPES: [(usize, usize, usize); 18] = [
    (4, 4, 4),
    (8, 8, 8),
    (16, 16, 16),
    (32, 32, 32),
    (64, 64, 64),
    (128, 128, 128),
    (32, 256, 32),
    (64, 512, 64),
    (96, 768, 96),
    (256, 256, 256),
    (256, 1024, 256),
    (8, 1024, 8),
    (256, 16, 256),
    (512, 64, 16),
    (64, 64, 1),
    (512, 512, 1),
    (1, 64, 64),
    (1, 512, 512),
];

/// Bits of each significand, largest exponent, and share of nonzero entries.
const OPERANDS: [(u32, i32, f64); 14] = [
    (8, 0, 1.0),
    (12, 2, 1.0),
    (24, 0, 1.0),
    (24, 10, 1.0),
    (53, 0, 1.0),
    (53, 10, 1.0),
    (53, 40, 1.0),
    (53, 90, 1.0),
    (24, 0, 0.5),
    (53, 10, 0.5),
    (53, 40, 0.5),
    (24, 0, 0.1),
    (53, 40, 0.1),
    (53, 10, 0.03),
];

const ARMS: [ExactGemmSelect; 4] = [
    ExactGemmSelect::BoundedLimb,
    ExactGemmSelect::SparsePanel,
    ExactGemmSelect::OutputLatticeCrt,
    ExactGemmSelect::OutputLatticeLowByte,
];

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Signed integers of `bits` bits times `2^e` with `e` in `-spread..=spread`.
fn operand(len: usize, (bits, spread, density): (u32, i32, f64), state: &mut u64) -> Vec<f64> {
    let entry = |_| {
        let r = next(state);
        let nonzero = ((next(state) >> 11) as f64) < density * (1u64 << 53) as f64;
        let e = (next(state) % (2 * spread as u64 + 1)) as i32 - spread;
        let mantissa = (r >> (64 - bits)) | 1 | (1 << (bits - 1));
        let v = if nonzero {
            ldexp_f64(mantissa as f64, e)
        } else {
            0.0
        };
        if r & 1 == 0 { v } else { -v }
    };
    (0..len).map(entry).collect()
}

fn shortest_ns(mut run: impl FnMut()) -> u128 {
    run();
    let start = Instant::now();
    let (mut best, mut runs) = (u128::MAX, 0);
    loop {
        let t = Instant::now();
        run();
        best = best.min(t.elapsed().as_nanos());
        runs += 1;
        let spent = start.elapsed().as_millis();
        if (runs >= 5 && spent > 15) || (runs >= 2 && spent > 250) {
            return best;
        }
    }
}

fn main() {
    let mut state = 88_172_645_463_325_252;
    println!(
        "m\tk\tn\tbits\tspread\tdensity\twidth\tchannels\tactive\tlimb\tsparse\tcrt\tlow_byte"
    );
    for (m, k, n) in SHAPES {
        for kind in OPERANDS {
            let a = operand(m * k, kind, &mut state);
            let b = operand(k * n, kind, &mut state);
            let plan = plan_output_lattice(&a, &b, m, k, n).unwrap();
            let (_, _, channels) = output_lattice_crt_gemm(&a, &b, m, k, n, false).unwrap();
            let (bits, spread, density) = kind;
            let (width, active) = (plan.bit_width, plan.active_products);
            print!("{m}\t{k}\t{n}\t{bits}\t{spread}\t{density}\t{width}\t{channels}\t{active}");
            let mut out = vec![0.0; m * n];
            for (i, arm) in ARMS.into_iter().enumerate() {
                let run = || exact_gemm_dispatch_into(&a, &b, m, k, n, arm, &mut out).unwrap();
                let runs = i < 2 || channels > 0;
                let ns = if runs { shortest_ns(run) } else { 0 };
                print!("\t{ns}");
            }
            println!();
        }
    }
}

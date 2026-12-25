//! Time of `ReproAcc::add_prod` in a Rust program: the medians and the shortest times in ns.
use rgsafemath_core::ReproAcc;
use std::hint::black_box;
use std::time::Instant;

const PAIRS: usize = 4096;
const PASSES: usize = 400;

fn main() {
    let name = std::env::args().nth(1).unwrap_or_default();
    let mut state = 1_u64;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut number = |from: u64, count: u64| {
        let field = from + next() % count;
        f64::from_bits(next() & 0x800f_ffff_ffff_ffff | field << 52)
    };
    let wide: Vec<_> = (0..PAIRS)
        .map(|_| (number(623, 800), number(623, 800)))
        .collect();
    let near: Vec<_> = (0..PAIRS)
        .map(|_| (number(1020, 7), number(1020, 7)))
        .collect();
    let tiny: Vec<_> = (0..PAIRS)
        .map(|i| {
            (
                number(if i % 2 == 1 { 0 } else { 1023 }, 1),
                number(1023, 1),
            )
        })
        .collect();
    let sets = [
        ("exponents -400..399", wide),
        ("exponents -3..3", near),
        ("half with a subnormal factor", tiny),
    ];
    for (kind, pairs) in &sets {
        let mut times = [Vec::new(), Vec::new()];
        for _ in 0..15 {
            let mut acc = ReproAcc::new();
            let start = Instant::now();
            for _ in 0..PASSES {
                for &(x, y) in black_box(pairs) {
                    acc.add_prod(x, y);
                }
            }
            times[0].push(start.elapsed().as_nanos() as f64 / (PASSES * PAIRS) as f64);
            black_box(acc.finalize());
            let start = Instant::now();
            for _ in 0..PASSES {
                for &(x, _) in black_box(pairs) {
                    acc.add(x);
                }
            }
            times[1].push(start.elapsed().as_nanos() as f64 / (PASSES * PAIRS) as f64);
            black_box(acc.finalize());
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        println!(
            "Rust {kind:<30} {name:<28}  add_prod {:6.3} ({:6.3})  add {:6.3} ({:6.3})",
            times[0][7], times[0][0], times[1][7], times[1][0]
        );
    }
}

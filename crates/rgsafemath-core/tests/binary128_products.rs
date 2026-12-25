// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use rgsafemath_core::binary128::{
    Acc, Binary128, Binary128Opts, Block, Tier, gemm, gemv, mul_slice,
};

fn opts(block: Block, acc: Acc, threads: u32) -> Binary128Opts {
    Binary128Opts {
        arith: 0,
        accumulate: acc as u32,
        block: block as u32,
        threads,
        tier: Tier::Scalar as u32,
        prefetch: 1,
        streaming: 1,
        share: 0,
    }
}

fn sample(n: usize, seed: u64) -> Vec<Binary128> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        let exp = 0x3fff + ((state >> 17) % 21);
        let hi = if state & 1 == 0 {
            exp << 48
        } else {
            (exp << 48) | (1u64 << 63)
        };
        out.push(Binary128::from_bits(state, hi | (state & 0xff)));
    }
    out
}

fn naive(a: &[Binary128], b: &[Binary128], m: usize, n: usize, k: usize) -> Vec<Binary128> {
    let mut c = vec![Binary128::ZERO; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = Binary128::ZERO;
            for p in 0..k {
                acc = a[i * k + p].fma(b[p * n + j], acc);
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn unit_interval(n: usize, seed: u64) -> Vec<Binary128> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        out.push(Binary128::from_bits(
            state,
            0x3fff_0000_0000_0000 | (state & 0x0000_ffff_ffff_ffff),
        ));
    }
    out
}

#[test]
fn unit_interval_product_matches_the_fma() {
    for (m, n, k) in [(8usize, 8, 32), (16, 16, 64), (7, 13, 40)] {
        let a = unit_interval(m * k, 3);
        let b = unit_interval(k * n, 9);
        let expect = naive(&a, &b, m, n, k);
        for threads in [1u32, 4] {
            for block in [Block::Blocked, Block::Unblocked] {
                let mut c = vec![Binary128::NAN; m * n];
                gemm(&a, &b, &mut c, m, n, k, opts(block, Acc::Plain, threads)).unwrap();
                assert_eq!(c, expect, "{m}x{k}x{n} {block:?} threads {threads}");
            }
        }
    }
}

#[test]
fn products_match_the_unblocked_fma() {
    let m = 37;
    let n = 41;
    let k = 35;
    let a = sample(m * k, 3);
    let b = sample(k * n, 9);
    let expect = naive(&a, &b, m, n, k);
    for threads in [1u32, 2, 4] {
        for block in [Block::Blocked, Block::Unblocked] {
            let mut c = vec![Binary128::NAN; m * n];
            gemm(&a, &b, &mut c, m, n, k, opts(block, Acc::Plain, threads)).unwrap();
            assert_eq!(c, expect, "{block:?} threads {threads}");
        }
    }
}

#[test]
fn reproducible_product_ignores_the_thread_count() {
    let m = 9;
    let n = 6;
    let k = 12;
    let a = sample(m * k, 11);
    let b = sample(k * n, 13);
    let mut first = vec![Binary128::ZERO; m * n];
    gemm(
        &a,
        &b,
        &mut first,
        m,
        n,
        k,
        opts(Block::Blocked, Acc::Reproducible, 1),
    )
    .unwrap();
    for threads in [2u32, 4] {
        let mut c = vec![Binary128::ZERO; m * n];
        gemm(
            &a,
            &b,
            &mut c,
            m,
            n,
            k,
            opts(Block::Unblocked, Acc::Reproducible, threads),
        )
        .unwrap();
        assert_eq!(c, first, "threads {threads}");
    }
    let mut y = vec![Binary128::NAN; m];
    gemv(
        &a,
        m,
        k,
        &b[..k],
        &mut y,
        opts(Block::Blocked, Acc::Reproducible, 4),
    )
    .unwrap();
    let mut y1 = vec![Binary128::ZERO; m];
    gemv(
        &a,
        m,
        k,
        &b[..k],
        &mut y1,
        opts(Block::Blocked, Acc::Reproducible, 1),
    )
    .unwrap();
    assert_eq!(y, y1);
}

#[test]
fn empty_and_rejected_shapes() {
    let a = [Binary128::ONE];
    let mut c = [Binary128::ONE; 4];
    gemm(&a, &a, &mut c, 2, 2, 0, Binary128Opts::correct()).unwrap();
    assert_eq!(c, [Binary128::ZERO; 4]);
    assert!(gemm(&a, &a, &mut c, 3, 3, 3, Binary128Opts::correct()).is_err());
    let mut y = [Binary128::ZERO; 1];
    let x = [Binary128::ONE, Binary128::TWO];
    mul_slice(&x, &a, &mut y, Binary128Opts::correct()).unwrap_err();
    mul_slice(&a, &a, &mut y, Binary128Opts::correct()).unwrap();
    assert_eq!(y[0], Binary128::ONE);
}

#[test]
fn later_k_panel_is_added_once() {
    let (m, n, k) = (4usize, 4, 200);
    let mut a = vec![Binary128::ONE; m * k];
    let mut b = vec![Binary128::ONE; k * n];
    b[128 * n + 1] = -Binary128::ONE;
    a[k + 150] = -Binary128::ONE;
    let expect = naive(&a, &b, m, n, k);
    assert_eq!(expect[0], Binary128::from_i64(200));
    for threads in [1u32, 4] {
        for block in [Block::Blocked, Block::Unblocked] {
            let mut c = vec![Binary128::NAN; m * n];
            gemm(&a, &b, &mut c, m, n, k, opts(block, Acc::Plain, threads)).unwrap();
            assert_eq!(c, expect, "{block:?} threads {threads}");
        }
    }
    let a = vec![Binary128::ONE; 2 * 200];
    let mut b = vec![Binary128::ONE; 200 * 2];
    b[128 * 2 + 1] = -Binary128::ONE;
    let expect = naive(&a, &b, 2, 2, 200);
    for block in [Block::Blocked, Block::Unblocked] {
        let mut c = vec![Binary128::NAN; 4];
        gemm(&a, &b, &mut c, 2, 2, 200, opts(block, Acc::Plain, 1)).unwrap();
        assert_eq!(c, expect, "{block:?}");
    }
}

fn assert_left_fold(a: &[Binary128], b: &[Binary128], m: usize, n: usize, k: usize) {
    let expect = naive(a, b, m, n, k);
    for threads in [1u32, 4] {
        for block in [Block::Blocked, Block::Unblocked] {
            for prefetch in [0u32, 1] {
                let mut opt = opts(block, Acc::Plain, threads);
                opt.prefetch = prefetch;
                let mut c = vec![Binary128::NAN; m * n];
                gemm(a, b, &mut c, m, n, k, opt).unwrap();
                assert_eq!(
                    c, expect,
                    "m {m} n {n} k {k} {block:?} threads {threads} prefetch {prefetch}"
                );
            }
        }
    }
}

#[test]
fn measured_later_panel_matches_the_left_fold() {
    // The reported shape is 1 by 2 by 200, with one rejected lane in column 1.
    let (m, n, k) = (1usize, 2usize, 200usize);
    let a = vec![Binary128::ONE; m * k];
    let mut b = vec![Binary128::ONE; k * n];
    b[128 * n + 1] = -Binary128::ONE;
    let expect = naive(&a, &b, m, n, k);
    assert_eq!(expect[0], Binary128::from_i64(200));
    assert_eq!(expect[1], Binary128::from_i64(198));
    assert_left_fold(&a, &b, m, n, k);

    let k = 129usize;
    let a = vec![Binary128::ONE; k];
    let mut b = vec![Binary128::ONE; k * n];
    b[128 * n + 1] = -Binary128::ONE;
    let expect = naive(&a, &b, 1, n, k);
    assert_eq!(expect[0], Binary128::from_i64(129));
    assert_eq!(expect[1], Binary128::from_i64(127));
    assert_left_fold(&a, &b, 1, n, k);
}

#[test]
fn later_panel_rejection_matches_across_rows() {
    let (m, n, k) = (4usize, 4usize, 129usize);
    let mut a = vec![Binary128::ONE; m * k];
    a[k + 128] = -Binary128::ONE;
    let b = vec![Binary128::ONE; k * n];
    assert_left_fold(&a, &b, m, n, k);

    let (m, n, k) = (8usize, 4usize, 129usize);
    let a = vec![Binary128::ONE; m * k];
    let mut b = vec![Binary128::ONE; k * n];
    b[128 * n + 1] = -Binary128::ONE;
    assert_left_fold(&a, &b, m, n, k);

    // A zero is outside the fast dot, so the third panel takes the fallback.
    let (m, n, k) = (2usize, 4usize, 257usize);
    let a = vec![Binary128::ONE; m * k];
    let mut b = vec![Binary128::ONE; k * n];
    b[256 * n + 1] = Binary128::ZERO;
    let expect = naive(&a, &b, m, n, k);
    assert_eq!(expect[0], Binary128::from_i64(257));
    assert_eq!(expect[1], Binary128::from_i64(256));
    assert_left_fold(&a, &b, m, n, k);
}

#[test]
fn reproducible_odd_shapes_match_the_dot() {
    for (m, n, k) in [(5usize, 7, 9), (3, 1, 17), (8, 6, 40)] {
        let a = sample(m * k, 19);
        let b = sample(k * n, 23);
        for threads in [1u32, 4] {
            for block in [Block::Blocked, Block::Unblocked] {
                let mut c = vec![Binary128::NAN; m * n];
                gemm(
                    &a,
                    &b,
                    &mut c,
                    m,
                    n,
                    k,
                    opts(block, Acc::Reproducible, threads),
                )
                .unwrap();
                for i in 0..m {
                    for j in 0..n {
                        let mut col = Vec::with_capacity(k);
                        for p in 0..k {
                            col.push(b[p * n + j]);
                        }
                        let expect = rgsafemath_core::binary128::dot(
                            &a[i * k..(i + 1) * k],
                            &col,
                            opts(Block::Unblocked, Acc::Reproducible, 1),
                        );
                        assert_eq!(c[i * n + j], expect, "{m}x{n}x{k} {block:?} t {threads}");
                    }
                }
            }
        }
    }
}

#[test]
fn unit_interval_unblocked_and_prefetch_match() {
    let (m, n, k) = (5usize, 9, 300);
    let a = unit_interval(m * k, 5);
    let b = unit_interval(k * n, 7);
    let expect = naive(&a, &b, m, n, k);
    for prefetch in [0u32, 1] {
        for block in [Block::Blocked, Block::Unblocked] {
            let mut o = opts(block, Acc::Plain, 1);
            o.prefetch = prefetch;
            let mut c = vec![Binary128::NAN; m * n];
            gemm(&a, &b, &mut c, m, n, k, o).unwrap();
            assert_eq!(c, expect, "{block:?} prefetch {prefetch}");
        }
    }
}

/// The compensated product of a row with an infinity is that infinity.
#[test]
fn a_compensated_product_keeps_an_infinity() {
    for k in [1, 5, 40] {
        let mut a = unit_interval(2 * k, 3);
        let b = unit_interval(k * 9, 9);
        a[k / 2] = Binary128::NEG_INFINITY;
        let o = opts(Block::Blocked, Acc::Compensated, 1);
        let mut c = vec![Binary128::NAN; 18];
        gemm(&a, &b, &mut c, 2, 9, k, o).unwrap();
        assert!(c[..9].iter().all(|&c| c == Binary128::NEG_INFINITY));
        assert!(c[9..].iter().all(|c| c.is_finite()));
        let mut y = vec![Binary128::NAN; 2];
        gemv(&a, 2, k, &b[..k], &mut y, o).unwrap();
        assert!(y[0] == Binary128::NEG_INFINITY && y[1].is_finite());
    }
}

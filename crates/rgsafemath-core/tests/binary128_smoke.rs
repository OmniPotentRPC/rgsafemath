// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use rgsafemath_core::binary128::{
    add_slice, div_slice, fma_slice, mul_slice, sqrt_slice, sub_slice,
};
use rgsafemath_core::{Arith, Binary128, Binary128Opts, Tier};

fn q(lo: u64, hi: u64) -> Binary128 {
    Binary128::from_bits(lo, hi)
}

#[test]
fn identities() {
    let one = Binary128::ONE;
    let two = Binary128::TWO;
    assert_eq!(one + one, two);
    assert_eq!(one + two, q(0, 0x4000_8000_0000_0000));
    assert_eq!(
        two * q(0, 0x4000_8000_0000_0000),
        q(0, 0x4001_8000_0000_0000)
    );
    assert_eq!(one / two, q(0, 0x3ffe_0000_0000_0000));
    assert_eq!((one + one).sqrt(), two.sqrt());
    assert_eq!(two.sqrt(), q(0, 0x3fff_0000_0000_0000).mul(two).sqrt());
    assert_eq!(
        Binary128::from_bits(0, 0x4000_0000_0000_0000).sqrt(),
        two.sqrt()
    );
    assert_eq!(q(0, 0x4001_0000_0000_0000).sqrt(), two);
    assert_eq!(one.fma(two, one), q(0, 0x4000_8000_0000_0000));
}

#[test]
fn signed_zeros_and_specials() {
    assert_eq!(
        Binary128::NEG_ZERO + Binary128::NEG_ZERO,
        Binary128::NEG_ZERO
    );
    assert_eq!(Binary128::ONE + Binary128::ONE.neg(), Binary128::ZERO);
    assert_eq!(Binary128::NEG_ZERO + Binary128::ZERO, Binary128::ZERO);
    assert!((Binary128::INFINITY + Binary128::NEG_INFINITY).is_nan());
    assert!((Binary128::ZERO / Binary128::ZERO).is_nan());
    assert_eq!(Binary128::ONE / Binary128::ZERO, Binary128::INFINITY);
    assert_eq!(
        Binary128::ONE / Binary128::NEG_ZERO,
        Binary128::NEG_INFINITY
    );
    assert!((Binary128::ZERO * Binary128::INFINITY).is_nan());
    assert_eq!(Binary128::NEG_ZERO.sqrt(), Binary128::NEG_ZERO);
    assert!((Binary128::ONE.neg().sqrt()).is_nan());
    assert_eq!(Binary128::INFINITY.sqrt(), Binary128::INFINITY);
}

#[test]
fn rounding_ties() {
    // 1 + 2^(-113) is the tie between 1 and the next binary128. The LSB of 1
    // is even, so the sum stays 1.
    let half_ulp = Binary128::from_bits(0, 0x3f8e_0000_0000_0000);
    assert_eq!(Binary128::ONE + half_ulp, Binary128::ONE);
    // Just above the tie rounds away from 1.
    let over = Binary128::from_bits(1, 0x3f8e_0000_0000_0000);
    let next = Binary128::from_bits(1, 0x3fff_0000_0000_0000);
    assert_eq!(Binary128::ONE + over, next);
}

#[test]
fn short_subnormal_square_roots_keep_every_bit() {
    // Input, nearest square root, and toward-zero square root.
    // `3 * 2^-16494` has a clear round bit, so both modes match.
    // `(2^80 + 1) * 2^-16494` rounds up to nearest.
    // The least subnormal is an exact power of two.
    // Four is an exact normal in the same slice.
    let rows = [
        (
            q(3, 0),
            q(0xa73b_2574_2d70_78b8, 0x1fc8_bb67_ae85_84ca),
            q(0xa73b_2574_2d70_78b8, 0x1fc8_bb67_ae85_84ca),
        ),
        (
            q(1, 1 << 16),
            q(0x8000_0000, 0x1ff0_0000_0000_0000),
            q(0x7fff_ffff, 0x1ff0_0000_0000_0000),
        ),
        (
            q(1, 0),
            q(0, 0x1fc8_0000_0000_0000),
            q(0, 0x1fc8_0000_0000_0000),
        ),
        (q(0, 0x4001_0000_0000_0000), Binary128::TWO, Binary128::TWO),
    ];
    let inputs = [rows[0].0, rows[1].0, rows[2].0, rows[3].0];
    for (input, nearest, _) in rows {
        assert_eq!(input.sqrt(), nearest);
    }
    for tier in 0u32..=5 {
        for threads in [1u32, 4] {
            let nearest_opts = Binary128Opts {
                tier,
                threads,
                ..Binary128Opts::default()
            };
            let toward = Binary128Opts {
                arith: Arith::TowardZero as u32,
                tier,
                threads,
                ..Binary128Opts::default()
            };
            let mut near_out = [Binary128::ZERO; 4];
            let mut tz_out = [Binary128::ZERO; 4];
            sqrt_slice(&inputs, &mut near_out, nearest_opts).unwrap();
            sqrt_slice(&inputs, &mut tz_out, toward).unwrap();
            for (i, (_, nearest, toward_zero)) in rows.iter().enumerate() {
                assert_eq!(near_out[i], *nearest);
                assert_eq!(tz_out[i], *toward_zero);
            }
        }
    }
}

#[test]
fn short_subnormal_arithmetic_keeps_every_bit() {
    // The same three witnesses as the square-root regression.
    let three = q(3, 0);
    let neg3 = q(3, 0x8000_0000_0000_0000);
    let least = q(1, 0);
    let wide = q(1, 1 << 16);
    let half = q(0, 0x3ffe_0000_0000_0000);

    assert_eq!(three + three, q(6, 0));
    assert_eq!(three - three, Binary128::ZERO);
    assert_eq!(neg3 + three, Binary128::ZERO);
    assert_eq!(least + least, q(2, 0));
    // `3 * 2^-16495` is the tie between 1 and 2 ulps. Even keeps 2.
    assert_eq!(three * half, q(2, 0));
    // The product of two short subnormals underflows. The sign is kept.
    assert_eq!(neg3 * three, Binary128::NEG_ZERO);
    assert_eq!(three * three, Binary128::ZERO);
    assert_eq!(three / least, q(0, 0x4000_8000_0000_0000));
    assert_eq!(least / least, Binary128::ONE);
    assert_eq!(
        wide / three,
        q(0x5555_5556_aaaa_aaab, 0x404d_5555_5555_5555)
    );
    assert_eq!(
        three / wide,
        q(0xffff_fffe_8000_0000, 0x3fb0_7fff_ffff_ffff)
    );
    // `wide * 1/2 + least` is halfway. The even subnormal keeps low limb 2.
    assert_eq!(wide.fma(half, least), q(2, 0x8000));
    // Cancelling the rounded product leaves the negative tie, which is -0.
    assert_eq!(three.fma(half, (three * half).neg()), Binary128::NEG_ZERO);
    // A product of two least values is too small to move `three`.
    assert_eq!(least.fma(least, three), three);

    let mut out = [Binary128::ZERO];
    let tz = Binary128Opts {
        arith: Arith::TowardZero as u32,
        ..Binary128Opts::default()
    };
    mul_slice(&[three], &[half], &mut out, tz).unwrap();
    assert_eq!(out[0], q(1, 0));
    div_slice(&[wide], &[three], &mut out, tz).unwrap();
    assert_eq!(out[0], q(0x5555_5556_aaaa_aaaa, 0x404d_5555_5555_5555));
    fma_slice(&[wide], &[half], &[least], &mut out, tz).unwrap();
    assert_eq!(out[0], q(1, 0x8000));
    add_slice(&[three], &[three], &mut out, tz).unwrap();
    assert_eq!(out[0], q(6, 0));

    // A length past every lane width, with subnormals in each chunk.
    let a = [three, neg3, least, wide, three, least, wide, neg3, three];
    let b = [three, three, least, half, wide, half, three, least, neg3];
    let scalar = [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
        a[6] + b[6],
        a[7] + b[7],
        a[8] + b[8],
    ];
    let scalar_sub = [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
        a[6] - b[6],
        a[7] - b[7],
        a[8] - b[8],
    ];
    for tier in [Tier::Scalar, Tier::Sse2, Tier::Avx2, Tier::Avx512] {
        let opts = Binary128Opts {
            arith: Arith::Correct as u32,
            tier: tier as u32,
            ..Binary128Opts::default()
        };
        let mut got = [Binary128::ZERO; 9];
        add_slice(&a, &b, &mut got, opts).unwrap();
        assert_eq!(got, scalar);
        sub_slice(&a, &b, &mut got, opts).unwrap();
        assert_eq!(got, scalar_sub);
    }
}

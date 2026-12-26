// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use rgsafemath_core::{Acc, Arith, Binary128, Binary128Opts};

fn opts(acc: Acc, threads: u32) -> Binary128Opts {
    Binary128Opts {
        arith: Arith::Correct as u32,
        accumulate: acc as u32,
        block: 0,
        threads,
        tier: 1,
        prefetch: 0,
        streaming: 0,
        share: 0,
    }
}

#[test]
fn f64_round_trip_and_narrowing() {
    let samples = [
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::from_bits(1),
        f64::from_bits(0x0010_0000_0000_0001),
        0.1,
        -3.5,
    ];
    for x in samples {
        let back = Binary128::from_f64(x).to_f64();
        assert_eq!(back.to_bits(), x.to_bits(), "{x}");
    }
    assert_eq!(
        Binary128::from_f32(0.1f32).to_f32().to_bits(),
        0.1f32.to_bits()
    );
    assert_eq!(Binary128::from_i64(-3).to_i64(), Some(-3));
    assert_eq!(
        Binary128::from_u64(u64::MAX).to_u128(),
        Some(u128::from(u64::MAX))
    );
    assert_eq!(Binary128::from_i128(i128::MIN).to_i128(), Some(i128::MIN));
    assert_eq!(Binary128::parse("1.5").unwrap().to_i64(), Some(2));
    assert_eq!(Binary128::parse("2.5").unwrap().to_i64(), Some(2));
    assert_eq!(Binary128::parse("0.5").unwrap().to_i64(), Some(0));
    assert_eq!(Binary128::parse("-1.5").unwrap().to_i64(), Some(-2));
}

#[test]
fn text_round_trip_and_tenth() {
    for value in [
        Binary128::ONE,
        Binary128::TWO,
        Binary128::from_f64(0.5),
        Binary128::from_i64(-7),
    ] {
        let hex = value.to_hex();
        assert_eq!(Binary128::parse(&hex), Some(value), "{hex}");
        let dec = value.to_decimal();
        assert_eq!(Binary128::parse(&dec), Some(value), "{dec}");
    }
    let tenth = Binary128::parse("0.1").unwrap();
    assert_ne!(tenth, Binary128::from_f64(0.1));
    assert_eq!(
        tenth.to_bits(),
        (0x9999_9999_9999_999a, 0x3ffb_9999_9999_9999)
    );
    assert_eq!(Binary128::parse("1e-4960").unwrap().to_bits(), (0x25b44, 0));
    assert_eq!(Binary128::parse(&tenth.to_decimal()), Some(tenth));
    assert_eq!(Binary128::parse(&tenth.to_hex()), Some(tenth));
    assert_eq!(Binary128::parse("0x1p+1"), Some(Binary128::TWO));
    assert_eq!(Binary128::parse("inf"), Some(Binary128::INFINITY));
    assert_eq!(
        Binary128::parse("-0").unwrap().to_bits(),
        Binary128::NEG_ZERO.to_bits()
    );
}

#[test]
fn reproducible_sum_is_exact() {
    let tiny = Binary128::from_f64(2.0_f64.powi(-200));
    let values = [Binary128::ONE, tiny, -Binary128::ONE];
    let got = rgsafemath_core::binary128::sum(&values, opts(Acc::Reproducible, 1));
    assert_eq!(got, tiny);
    let plain = rgsafemath_core::binary128::sum(&values, opts(Acc::Plain, 1));
    assert_eq!(plain, Binary128::ZERO);
    let comp = rgsafemath_core::binary128::sum(&values, opts(Acc::Compensated, 1));
    assert_eq!(comp, tiny);

    let pair = [Binary128::from_f64(1.25), Binary128::from_f64(-0.5)];
    let added = pair[0] + pair[1];
    assert_eq!(
        rgsafemath_core::binary128::sum(&pair, opts(Acc::Reproducible, 1)),
        added
    );

    let zeros = [Binary128::NEG_ZERO, Binary128::NEG_ZERO];
    assert_eq!(
        rgsafemath_core::binary128::sum(&zeros, opts(Acc::Reproducible, 1)),
        Binary128::NEG_ZERO
    );
    assert_eq!(
        rgsafemath_core::binary128::sum(
            &[Binary128::ONE, -Binary128::ONE],
            opts(Acc::Reproducible, 1)
        ),
        Binary128::ZERO
    );
}

#[test]
fn reproducible_dot_matches_product() {
    let x = [Binary128::from_f64(1.25), Binary128::from_f64(-2.0)];
    let y = [Binary128::from_f64(0.5), Binary128::from_f64(4.0)];
    let exact = x[0] * y[0] + x[1] * y[1];
    let got = rgsafemath_core::binary128::dot(&x, &y, opts(Acc::Reproducible, 1));
    assert_eq!(got, exact);
    let norm = rgsafemath_core::binary128::norm2(
        &[Binary128::from_i64(3), Binary128::from_i64(4)],
        opts(Acc::Reproducible, 1),
    );
    assert_eq!(norm, Binary128::from_i64(5));
}

#[cfg(feature = "par")]
#[test]
fn reproducible_threads_agree() {
    let mut values = Vec::new();
    for i in 0..64 {
        values.push(Binary128::from_i64(i - 32));
    }
    let one = rgsafemath_core::binary128::sum(&values, opts(Acc::Reproducible, 1));
    let two = rgsafemath_core::binary128::sum(&values, opts(Acc::Reproducible, 2));
    let four = rgsafemath_core::binary128::sum(&values, opts(Acc::Reproducible, 4));
    assert_eq!(one, two);
    assert_eq!(one, four);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..32 {
        xs.push(Binary128::from_f64((i as f64) * 0.5 - 3.0));
        ys.push(Binary128::from_f64((i as f64) * -0.25 + 1.0));
    }
    let d1 = rgsafemath_core::binary128::dot(&xs, &ys, opts(Acc::Reproducible, 1));
    let d2 = rgsafemath_core::binary128::dot(&xs, &ys, opts(Acc::Reproducible, 2));
    let d4 = rgsafemath_core::binary128::dot(&xs, &ys, opts(Acc::Reproducible, 4));
    assert_eq!(d1, d2);
    assert_eq!(d1, d4);
}

#[test]
fn integer_conversions_reject_two_to_the_128() {
    let below = Binary128::from_bits(u64::MAX, 0x407e_ffff_ffff_ffff);
    let at = Binary128::from_bits(0, 0x407f_0000_0000_0000);
    let above = Binary128::from_bits(1, 0x407f_0000_0000_0000);
    // The spacing of binary128 just below 2^128 is 2^15.
    let max_u128 = u128::MAX - ((1u128 << 15) - 1);
    assert_eq!(below.to_u128(), Some(max_u128));
    assert_eq!((-below).to_u128(), None);
    assert_eq!(below.to_i128(), None);
    assert_eq!(below.to_u64(), None);
    assert_eq!(below.to_i64(), None);
    for x in [at, above, -at, -above] {
        assert_eq!(x.to_u128(), None, "{x:?}");
        assert_eq!(x.to_i128(), None, "{x:?}");
        assert_eq!(x.to_u64(), None, "{x:?}");
        assert_eq!(x.to_i64(), None, "{x:?}");
    }
    let min_i128 = Binary128::from_bits(0, 0xc07e_0000_0000_0000);
    assert_eq!(min_i128.to_i128(), Some(i128::MIN));
}

fn thread_counts() -> &'static [u32] {
    if cfg!(feature = "par") { &[1, 4] } else { &[1] }
}

#[test]
fn reproducible_mixed_zeros_are_positive_zero() {
    let mixed = [Binary128::ZERO, Binary128::NEG_ZERO];
    let mixed_long = [
        Binary128::NEG_ZERO,
        Binary128::ZERO,
        Binary128::NEG_ZERO,
        Binary128::ZERO,
        Binary128::NEG_ZERO,
        Binary128::NEG_ZERO,
        Binary128::NEG_ZERO,
        Binary128::NEG_ZERO,
    ];
    let negative = [Binary128::NEG_ZERO; 8];
    let ones = [Binary128::ONE; 8];
    for &threads in thread_counts() {
        let o = opts(Acc::Reproducible, threads);
        assert_eq!(rgsafemath_core::binary128::sum(&mixed, o), Binary128::ZERO);
        assert_eq!(
            rgsafemath_core::binary128::sum(&mixed_long, o),
            Binary128::ZERO
        );
        assert_eq!(
            rgsafemath_core::binary128::sum(&negative, o),
            Binary128::NEG_ZERO
        );
        assert_eq!(
            rgsafemath_core::binary128::dot(&mixed, &ones[..2], o),
            Binary128::ZERO
        );
        assert_eq!(
            rgsafemath_core::binary128::dot(&mixed_long, &ones, o),
            Binary128::ZERO
        );
        assert_eq!(
            rgsafemath_core::binary128::dot(&negative, &ones, o),
            Binary128::NEG_ZERO
        );
        let mut c = [Binary128::ONE; 2];
        rgsafemath_core::binary128::gemm(&mixed_long[..4], &ones, &mut c, 1, 2, 4, o).unwrap();
        assert_eq!(c, [Binary128::ZERO; 2]);
        let mut c = [Binary128::ONE; 2];
        rgsafemath_core::binary128::gemm(&negative[..4], &ones, &mut c, 1, 2, 4, o).unwrap();
        assert_eq!(c, [Binary128::NEG_ZERO; 2]);
    }
}

#[test]
fn reductions_keep_the_first_nan() {
    let a = Binary128::from_bits(0x5555, 0x7fff_8000_0000_0002);
    let b = Binary128::from_bits(0x1111_2222_3333_4444, 0xffff_c000_0000_0001);
    let snan = Binary128::from_bits(7, 0xffff_0000_0000_0000);
    let quiet_snan = Binary128::from_bits(7, 0xffff_8000_0000_0000);
    let ones = [Binary128::ONE; 8];
    for acc in [Acc::Plain, Acc::Compensated, Acc::Reproducible] {
        for &threads in thread_counts() {
            let o = opts(acc, threads);
            let xs = [Binary128::ONE, a, b, Binary128::ONE];
            assert_eq!(rgsafemath_core::binary128::sum(&xs, o), a, "{acc:?}");
            assert_eq!(
                rgsafemath_core::binary128::dot(&xs, &ones[..4], o),
                a,
                "{acc:?}"
            );
            assert_eq!(
                rgsafemath_core::binary128::dot(&ones[..4], &[Binary128::ONE, b, a, a], o),
                b,
                "{acc:?}"
            );
            assert_eq!(
                rgsafemath_core::binary128::sum(&[snan, a], o),
                quiet_snan,
                "{acc:?}"
            );
            let mut c = [Binary128::ZERO; 1];
            rgsafemath_core::binary128::gemm(&xs, &ones[..4], &mut c, 1, 1, 4, o).unwrap();
            assert_eq!(c[0], a, "{acc:?}");
        }
    }
}

#[test]
fn long_and_far_literals_round_to_the_limit() {
    let inf = Binary128::INFINITY;
    assert_eq!(Binary128::parse("0x2p+2147483647"), Some(inf));
    assert_eq!(Binary128::parse("-0x2p+2147483647"), Some(-inf));
    assert_eq!(Binary128::parse("0x1p-2147483647"), Some(Binary128::ZERO));
    assert_eq!(
        Binary128::parse("-0x1p-2147483647"),
        Some(Binary128::NEG_ZERO)
    );
    let long = "1".to_string() + &"0".repeat(9846);
    assert_eq!(Binary128::parse(&long), Some(inf));
    assert_eq!(
        Binary128::parse(&format!("{long}e-9846")),
        Some(Binary128::ONE)
    );
    let tiny = format!("1e-{}", 9846 + 20_000);
    assert_eq!(Binary128::parse(&tiny), Some(Binary128::ZERO));
    let tiny = format!("-{}e-{}", "9".repeat(12_000), 20_000);
    assert_eq!(Binary128::parse(&tiny), Some(Binary128::NEG_ZERO));
    let half = format!("1{}e-{}", "0".repeat(12_000), 12_000);
    assert_eq!(Binary128::parse(&half), Some(Binary128::ONE));
}

#[test]
fn reductions_keep_an_invalid_sum_before_a_later_nan() {
    let nan = Binary128::from_bits(0x5555, 0x7fff_8000_0000_0002);
    // Long enough that four threads own separate ranges.
    let n = 4 * 4096;
    let mut xs = vec![Binary128::ONE; n];
    let ones = vec![Binary128::ONE; n];
    xs[0] = Binary128::INFINITY;
    xs[n / 4] = Binary128::NEG_INFINITY;
    xs[n / 4 + 1] = nan;
    let mut between = vec![Binary128::ONE; n];
    between[0] = Binary128::INFINITY;
    between[1] = nan;
    between[n / 4] = Binary128::NEG_INFINITY;
    for acc in [Acc::Plain, Acc::Compensated, Acc::Reproducible] {
        for &threads in thread_counts() {
            let o = opts(acc, threads);
            assert_eq!(
                rgsafemath_core::binary128::sum(&xs, o),
                Binary128::NAN,
                "{acc:?}"
            );
            assert_eq!(
                rgsafemath_core::binary128::dot(&xs, &ones, o),
                Binary128::NAN,
                "{acc:?}"
            );
            assert_eq!(rgsafemath_core::binary128::sum(&between, o), nan, "{acc:?}");
            assert_eq!(
                rgsafemath_core::binary128::dot(&between, &ones, o),
                nan,
                "{acc:?}"
            );
        }
    }
}

/// An infinity in one of the ranges, and a sum that overflows. The error of either is NaN.
#[test]
fn a_sum_that_is_not_finite_is_an_infinity_in_every_mode() {
    use rgsafemath_core::binary128::{dot, norm2, sum};
    let inf = Binary128::INFINITY;
    let most = Binary128::from_bits(u64::MAX, 0x7ffe_ffff_ffff_ffff);
    for n in [3, 4 * 4096] {
        for place in [0, n / 2, n - 1] {
            let ones = vec![Binary128::ONE; n];
            let mut xs = ones.clone();
            xs[place] = inf;
            let mut large = ones.clone();
            large[0] = most;
            large[place.max(1)] = most;
            for acc in [Acc::Plain, Acc::Compensated, Acc::Reproducible] {
                for &threads in thread_counts() {
                    let o = opts(acc, threads);
                    assert_eq!(sum(&xs, o), inf, "{acc:?}, {n} at {place}");
                    assert_eq!(dot(&xs, &ones, o), inf, "{acc:?}, {n} at {place}");
                    assert_eq!(norm2(&xs, o), inf, "{acc:?}, {n} at {place}");
                    assert_eq!(sum(&large, o), inf, "{acc:?}, {n} at {place}");
                    assert_eq!(dot(&large, &ones, o), inf, "{acc:?}, {n} at {place}");
                }
            }
        }
    }
}

/// Terms, products and running sums that overflow, where the result does not.
#[test]
fn a_finite_sum_survives_an_overflow_on_the_way() {
    use rgsafemath_core::binary128::{dot, norm2, sum};
    let power = |k: i32| Binary128::from_bits(0, ((16383 + k) as u64) << 48);
    let most = Binary128::from_bits(u64::MAX, 0x7ffe_ffff_ffff_ffff);
    let half = most * power(-1);
    for n in [4, 9, 4 * 4096] {
        let ones = vec![Binary128::ONE; n];
        for place in [0, n / 3, n - 3] {
            let mut xs = vec![Binary128::ZERO; n];
            xs[place..place + 3].copy_from_slice(&[most, half, most.neg()]);
            // Every product of these overflows.
            let up: Vec<_> = xs.iter().map(|&x| x * power(-1)).collect();
            let two = vec![power(1); n];
            let long: Vec<_> = xs.iter().map(|&x| x * power(-9000)).collect();
            let far = vec![power(9000); n];
            for arith in [Arith::Correct, Arith::Approximate, Arith::TowardZero] {
                for &threads in thread_counts() {
                    let mut o = opts(Acc::Compensated, threads);
                    o.arith = arith as u32;
                    let what = format!("{arith:?}, {n} at {place}, {threads} threads");
                    assert_eq!(sum(&xs, o), half, "{what}");
                    assert_eq!(dot(&xs, &ones, o), half, "{what}");
                    assert_eq!(dot(&up, &two, o), half, "{what}");
                    assert_eq!(dot(&long, &far, o), half, "{what}");
                    let mut legs = vec![Binary128::ZERO; n];
                    legs[place] = Binary128::from_f64(3.0) * power(16380);
                    legs[place + 1] = Binary128::from_f64(4.0) * power(16380);
                    let want = Binary128::from_f64(5.0) * power(16380);
                    assert_eq!(norm2(&legs, o), want, "{what}");
                    let over = norm2(&vec![most; n], o);
                    let largest = arith == Arith::TowardZero;
                    assert_eq!(over, if largest { most } else { Binary128::INFINITY });
                }
            }
        }
    }
}

fn decimal_times_pow5(mut digits: Vec<u8>, k: usize) -> String {
    for _ in 0..k {
        let mut carry = 0u32;
        for d in digits.iter_mut().rev() {
            let v = u32::from(*d) * 5 + carry;
            *d = (v % 10) as u8;
            carry = v / 10;
        }
        while carry > 0 {
            digits.insert(0, (carry % 10) as u8);
            carry /= 10;
        }
    }
    digits.into_iter().map(|d| char::from(b'0' + d)).collect()
}

fn decimal_of(mut n: u128) -> Vec<u8> {
    let mut digits = Vec::new();
    while n > 0 {
        digits.push((n % 10) as u8);
        n /= 10;
    }
    digits.reverse();
    digits
}

#[test]
fn long_decimal_midpoints_round_to_even() {
    // (2^113 + 3) * 2^-14038 is a tie between two binary128 values.
    let wide = decimal_times_pow5(decimal_of((1u128 << 113) + 3), 14038);
    let text = format!("{wide}e-14038");
    assert_eq!(
        Binary128::parse(&text).unwrap().to_bits(),
        (0x0000_0000_0000_0002, 0x099a_0000_0000_0000)
    );
    // 3 * 2^-16495 is the tie between the two smallest positive subnormals.
    let tiny = decimal_times_pow5(decimal_of(3), 16495);
    let text = format!("{tiny}e-16495");
    assert_eq!(Binary128::parse(&text).unwrap().to_bits(), (2, 0));
    assert_eq!(Binary128::parse("0x3p-16495").unwrap().to_bits(), (2, 0));
}

#[test]
fn fma_of_zero_product_and_opposite_zero_is_positive_zero() {
    let pz = Binary128::ZERO;
    let nz = Binary128::NEG_ZERO;
    let one = Binary128::ONE;
    let mone = Binary128::from_f64(-1.0);
    for (a, b) in [
        (pz, pz),
        (pz, one),
        (one, pz),
        (nz, nz),
        (nz, mone),
        (mone, nz),
    ] {
        assert_eq!(a.fma(b, nz).to_bits(), pz.to_bits());
        assert_eq!(a.fma(b, pz).to_bits(), pz.to_bits());
    }
    assert_eq!(nz.fma(one, nz).to_bits(), nz.to_bits());
}

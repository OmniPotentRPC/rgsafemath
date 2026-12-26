//! Sums whose terms or running sums leave the range of binary64 although the sum itself is finite.
//!
//! The terms are whole multiples of `UNIT`, so 128-bit integers give the exact sums.

use rgsafemath_core::eft::{self, Sum2};
use rgsafemath_core::elem::one_minus_sum;
use rgsafemath_core::frameops::{self, Row};
use rgsafemath_core::ozaki::{OzakiMode, ozaki2_dot, ozaki2_gemm};
use rgsafemath_core::siam;
use rgsafemath_core::simpson::simpson_sum_certified;

const MAX: f64 = f64::MAX;
const INF: f64 = f64::INFINITY;
/// `2^971`, the last bit of the largest number.
const UNIT: f64 = power(971);
const LARGEST: i64 = (1 << 53) - 1;

const fn power(exponent: i32) -> f64 {
    f64::from_bits(((1023 + exponent) as u64) << 52)
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// `n` numbers near the largest one, in units, that cancel to a sum in the range.
    fn units(&mut self, n: usize) -> Vec<i64> {
        let mut units: Vec<i64> = (0..n / 2)
            .map(|_| LARGEST - (self.next() >> 12) as i64)
            .collect();
        for i in 0..n / 2 {
            units.push((self.next() >> 24) as i64 - units[i]);
        }
        if n % 2 == 1 {
            units.push(LARGEST >> 2);
        }
        for i in (1..n).rev() {
            units.swap(i, self.below(i + 1));
        }
        units
    }
}

/// `sum * UNIT`, rounded once.
fn exact(sum: i128) -> f64 {
    sum as f64 * UNIT
}

fn total(units: &[i64]) -> f64 {
    exact(units.iter().map(|&u| i128::from(u)).sum())
}

fn values(units: &[i64]) -> Vec<f64> {
    units.iter().map(|&u| u as f64 * UNIT).collect()
}

/// Every sum of `x`, which has to be exact.
fn check_sums(x: &[f64], want: f64) {
    let n = x.len();
    let ones = vec![1.0; n];
    // The products overflow as well.
    let up: Vec<f64> = x.iter().map(|x| x * power(-500)).collect();
    let down = vec![power(500); n];
    let mut sums = vec![
        ("sum2", eft::sum2(x)),
        ("sum2_seq", eft::sum2_seq(x)),
        ("fab_sum", siam::fab_sum(x, 1 + n / 3)),
        ("frame_sum", frameops::frame_sum(x)),
    ];
    for k in 2..5 {
        sums.push(("sum_k", eft::sum_k(x, k)));
        sums.push(("dot_k", eft::dot_k(x, &ones, k)));
    }
    let mut out = [0.0];
    for (x, y) in [(x, &ones[..]), (&ones, x), (&up, &down)] {
        sums.push(("dot2", eft::dot2(x, y)));
        sums.push(("dot2_seq", eft::dot2_seq(x, y)));
        sums.push(("dot2_dekker", eft::dot2_dekker(x, y)));
        sums.push(("fused_norm_dot", siam::fused_norm_dot(x, y).2));
        #[cfg(feature = "std")]
        sums.push((
            "fused_norm_dot_parallel",
            siam::fused_norm_dot_parallel(x, y).2,
        ));
        eft::gemv_dot2(x, 1, n, y, &mut out);
        sums.push(("gemv_dot2", out[0]));
        eft::gemv_dot2_colmajor(x, 1, n, y, &mut out);
        sums.push(("gemv_dot2_colmajor", out[0]));
        eft::gemm_dot2(x, y, 1, n, 1, &mut out);
        sums.push(("gemm_dot2", out[0]));
        eft::gemm_dot2_colmajor(x, y, 1, n, 1, &mut out);
        sums.push(("gemm_dot2_colmajor", out[0]));
        let columns: Vec<usize> = (0..n).collect();
        eft::csr_dot2_residual(&[0, n], &columns, x, y, &[0.0], 1, 1, &mut out, None);
        sums.push(("csr_dot2_residual", -out[0]));
        let (product, bound, _) = ozaki2_dot(x, y, OzakiMode::Certified);
        let bound = bound.unwrap();
        assert!(product == want || (product - want).abs() <= bound);
        assert!(bound >= 0.0 && (want.is_finite() || bound == INF));
        assert_eq!(ozaki2_dot(x, y, OzakiMode::Accurate).0, product);
        let rows: Vec<Row> = x.iter().map(|&x| [1.0, x, 0.0]).collect();
        sums.push(("frame_centroid", frameops::frame_centroid(&rows, y)[1]));
        let units = vec![[1.0; 3]; n];
        let covariance = frameops::frame_covariance(&rows, &units, y);
        sums.push(("frame_covariance", covariance[1][2]));
        let origin = [0.0; 3];
        let covariance = frameops::frame_centered_covariance(&rows, &units, y, origin, origin);
        sums.push(("frame_centered_covariance", covariance[1][0]));
        let covariance = frameops::frame_exact_covariance(&rows, &units, y);
        sums.push(("frame_exact_covariance", covariance[1][0]));
    }
    if x.iter().all(|x| x % (2.0 * UNIT) == 0.0) {
        // Even units leave no tie for the one to break.
        sums.push(("one_minus_sum", -one_minus_sum(x)));
    }
    for (name, sum) in sums {
        assert_eq!(sum, want, "{name} of {n} terms");
    }
}

#[test]
fn two_terms_whose_error_overflows() {
    let x = [-3.5594711432566133e307, MAX];
    let want = x[0] + x[1];
    assert!(want.is_finite());
    check_sums(&x, want);
    check_sums(&[x[1], x[0]], want);
    check_sums(&[-x[0], -x[1]], -want);
    // The sum is a tie, and one less is below it.
    assert_eq!(-one_minus_sum(&x), want.next_down());
}

#[test]
fn running_sums_that_overflow() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for n in (2..70).chain([128, 1000, 4097]) {
        for _ in 0..if n < 70 { 20 } else { 2 } {
            let units = random.units(n);
            let want = total(&units);
            assert!(want.is_finite());
            check_sums(&values(&units), want);
        }
    }
}

#[test]
fn one_large_pair_at_every_place() {
    for n in 3..40 {
        for i in 0..n {
            let mut units = vec![1; n];
            units[i] = LARGEST;
            units[(i + n / 2) % n] = -LARGEST;
            let last = (i + 1) % n;
            if units[last] == 1 {
                units[last] = LARGEST;
            }
            check_sums(&values(&units), total(&units));
        }
    }
}

#[test]
fn a_sum_out_of_range_stays_infinite() {
    for n in 2..40 {
        let x = vec![-MAX; n];
        check_sums(&x, -INF);
    }
    // Half a unit above the largest number is a tie, and it rounds to infinity.
    assert_eq!(eft::sum2(&[MAX, 0.5 * UNIT, MAX, -MAX]), INF);
    let below = (0.5 * UNIT).next_down();
    assert_eq!(eft::sum2(&[MAX, below, MAX, -MAX]), MAX);
    // An infinite term decides, also after an overflow.
    assert_eq!(eft::sum2(&[MAX, MAX, -INF]), -INF);
    assert_eq!(eft::dot2(&[MAX, 2.0, -INF], &[MAX, 1.0, 1.0]), -INF);
    assert!(eft::sum2(&[INF, MAX, MAX, -INF]).is_nan());
}

#[test]
fn streaming_sums_take_the_largest_number() {
    let mut random = Random(7);
    let small = [0.0, 1.0, UNIT, 0.5 * UNIT, 1.5 * UNIT, 0.25 * MAX, MAX];
    let others = small.into_iter().chain((0..2000).map(|_| {
        let exponent = 900 + random.below(124) as u64;
        f64::from_bits((1023 + exponent) << 52 | random.next() >> 12)
    }));
    for other in others {
        for (a, b) in [(-other, MAX), (MAX, -other), (other, -MAX), (-MAX, other)] {
            let want = a + b;
            let (mut sum, mut fma, mut dekker) = (Sum2::new(), Sum2::new(), Sum2::new());
            for x in [a, b] {
                sum.add(x);
                fma.add_prod(0.5, x);
                fma.add_prod(x, 0.5);
                dekker.add_prod_dekker(x * power(-500), power(500));
            }
            let mut merged = Sum2::from_value(a);
            merged.merge(Sum2::from_value(b));
            for got in [sum, fma, dekker, merged] {
                assert_eq!(got.value(), want, "{a:e} + {b:e}");
                assert!(got.raw_comp().is_finite());
            }
            // What was rounded away is still there.
            sum.add(-want);
            let error = eft::sum2(&[a, b, -want]);
            assert_eq!(sum.value(), error, "{a:e} + {b:e}");
        }
    }
}

#[test]
fn products_and_matrices() {
    let (m, k, n) = (5, 18, 7);
    let mut random = Random(11);
    let rows: Vec<Vec<i64>> = (0..m).map(|_| random.units(k)).collect();
    let a = values(&rows.concat());
    let shift = |j: usize| 1_i128 << (3 * j);
    let b: Vec<f64> = (0..k * n).map(|i| shift(i % n) as f64).collect();
    let want = |i: usize, j: usize| exact(rows[i].iter().map(|&u| i128::from(u) * shift(j)).sum());
    let mut c = vec![0.0; m * n];
    eft::gemm_dot2(&a, &b, m, k, n, &mut c);
    let ozaki = ozaki2_gemm(&a, &b, m, k, n, OzakiMode::Certified);
    let bounds = ozaki.abs_bound.unwrap();
    let (mut finite, mut infinite) = (0, 0);
    for i in 0..m {
        for j in 0..n {
            let (at, want) = (i * n + j, want(i, j));
            assert_eq!(c[at], want, "{i} {j}");
            assert_eq!(ozaki.value[at], want, "{i} {j}");
            assert!(bounds[at] >= 0.0 && (want.is_finite() || bounds[at] == INF));
            *(if want.is_finite() {
                &mut finite
            } else {
                &mut infinite
            }) += 1;
        }
    }
    assert!(finite > 5 && infinite > 5);

    // Two right-hand sides, one of which overflows, and the sums of the sizes.
    let (indptr, columns): (Vec<usize>, Vec<usize>) = (
        (0..=m).map(|i| i * k).collect(),
        (0..m * k).map(|i| i % k).collect(),
    );
    let x: Vec<f64> = (0..2 * k).map(|i| shift(6 * (i % 2)) as f64).collect();
    let (mut r, mut sizes) = (vec![0.0; 2 * m], vec![0.0; 2 * m]);
    let rhs = vec![UNIT; 2 * m];
    eft::csr_dot2_residual(
        &indptr,
        &columns,
        &a,
        &x,
        &rhs,
        m,
        2,
        &mut r,
        Some(&mut sizes),
    );
    for i in 0..m {
        for j in 0..2 {
            let sum: i128 = rows[i].iter().map(|&u| i128::from(u) * shift(6 * j)).sum();
            assert_eq!(r[2 * i + j], exact(1 - sum), "{i} {j}");
        }
    }
    assert!(sizes.iter().all(|&s| s == INF));
}

/// The same function of numbers that are far inside the range tells the value.
fn assert_close(got: f64, want: f64, what: &str) {
    let error = (got - want).abs();
    assert!(
        got == want || error <= 2.0 * f64::EPSILON * want.abs(),
        "{what}: {got:e}, not {want:e}"
    );
}

#[test]
fn means_and_energies() {
    let mut random = Random(23);
    for n in 2..80 {
        let units = random.units(n);
        let x = values(&units);
        let scaled: Vec<f64> = units.iter().map(|&u| u as f64).collect();
        for mean in [frameops::frame_mean, frameops::frame_exact_mean] {
            assert_close(mean(&x), mean(&scaled) * UNIT, "mean");
            assert_close(mean(&vec![-MAX; n]), -MAX, "mean");
            assert!(mean(&[MAX, INF]) == INF && mean(&[-INF, INF]).is_nan());
        }
        // Speeds of up to `2^500`, and masses that make single energies overflow.
        let speeds: Vec<Row> = (0..n)
            .map(|_| core::array::from_fn(|_| (1 + random.below(8)) as f64 * power(497)))
            .collect();
        let slow: Vec<Row> = speeds.iter().map(|v| v.map(|v| v * power(-497))).collect();
        let masses: Vec<f64> = units.iter().map(|&u| u as f64 * power(-22)).collect();
        let light: Vec<f64> = units.iter().map(|&u| u as f64 * power(-60)).collect();
        for energy in [frameops::frame_kinetic, frameops::frame_exact_kinetic] {
            let want = energy(&light, &slow) * power(38) * power(497) * power(497);
            assert_close(energy(&masses, &speeds), want, "energy");
        }
    }
    // Twice the energy overflows, and the energy does not.
    let v = [[power(511), power(511), power(511)]];
    let want = 1.5 * power(1022);
    assert_eq!(frameops::frame_kinetic(&[1.0], &v), want);
    assert_eq!(frameops::frame_exact_kinetic(&[1.0], &v), want);
}

#[test]
fn polynomials() {
    let mut random = Random(41);
    let mut rescued = 0;
    for n in 1..40 {
        for _ in 0..50 {
            let units = random.units(n);
            let small: Vec<f64> = units.iter().map(|&u| u as f64).collect();
            let large = values(&units);
            for x in [
                1.0,
                -1.0,
                0.75,
                -1.25,
                (random.next() >> 11) as f64 * power(-53),
            ] {
                let want = siam::comp_horner(&small, x);
                let got = siam::comp_horner(&large, x);
                assert_close(got, want * UNIT, "Horner");
                rescued += usize::from(got.is_finite());
                let (want, bound) = siam::comp_clenshaw(&small, x);
                let (got, got_bound) = siam::comp_clenshaw(&large, x);
                if (want * UNIT).is_finite() {
                    let error = (got * power(-971) - want).abs();
                    assert!(error <= bound + got_bound * power(-971), "Clenshaw at {x}");
                    assert!(got_bound >= 0.0);
                } else {
                    assert!(got.is_infinite() && got_bound.is_nan());
                }
            }
        }
    }
    assert!(rescued > 1000);
    // The first step overflows, and the next coefficient brings it back.
    let half = 0.5 * MAX;
    assert_eq!(siam::comp_horner(&[-MAX, MAX, 0.0], 1.5), -0.75 * MAX);
    assert_eq!(siam::comp_horner(&[half, -MAX], 3.0), half);
    assert_eq!(siam::comp_horner(&[half, MAX], 3.0), INF);
}

#[test]
fn integrals() {
    let mut random = Random(5);
    for n in (3..60).step_by(2) {
        let units = random.units(n);
        let small: Vec<f64> = units.iter().map(|&u| u as f64).collect();
        for spacing in [1.0, 0.01, 1e-300] {
            let want = simpson_sum_certified(&small, spacing).unwrap() * UNIT;
            match simpson_sum_certified(&values(&units), spacing) {
                Ok(got) => assert_close(got, want, "Simpson"),
                Err(_) => assert!(want.is_infinite()),
            }
        }
    }
    let flat = [MAX; 9];
    assert_close(
        simpson_sum_certified(&flat, 0.125).unwrap(),
        MAX,
        "constant",
    );
    assert!(simpson_sum_certified(&flat, 1.0).is_err());
}

#[test]
fn a_nan_result_has_the_payload_of_the_first_nan() {
    let first = f64::from_bits(0x7ff8_0000_0000_0123);
    let second = f64::from_bits(0xfff8_0000_0000_0456);
    for n in [2, 5, 9, 40] {
        let mut x = vec![1.0; n];
        x[0] = first;
        x[n - 1] = second;
        let ones = vec![1.0; n];
        assert_eq!(eft::sum2(&x).to_bits(), first.to_bits(), "sum2 {n}");
        assert_eq!(eft::dot2(&x, &ones).to_bits(), first.to_bits(), "dot2 {n}");
        let mut rows = [0.0; 1];
        rgsafemath_core::dot2_rows(&x, &ones, 1, n, &mut rows);
        assert_eq!(rows[0].to_bits(), first.to_bits(), "dot2_rows {n}");
        x.reverse();
        assert_eq!(eft::sum2(&x).to_bits(), second.to_bits(), "sum2 {n}");
    }
}

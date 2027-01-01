// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Cholesky factor against factors, solutions and inverses that are known exactly, against its
//! stated error bounds, and with matrices that are not positive definite.

use rgsafemath_core::{
    SpdFactor, SpdFactorError, StorageOrder, exact_dot_f64, ldexp_f64, ln_certified,
    proves_noise_floor, proves_noise_floor_packed, proves_positive_definite,
    proves_positive_definite_packed,
};

const U: f64 = f64::EPSILON / 2.0;
const ORDERS: [StorageOrder; 2] = [StorageOrder::RowMajor, StorageOrder::ColMajor];

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// An integer of `[lo, hi]`.
    fn integer(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }

    /// A number of `[-1, 1)`.
    fn signed(&mut self) -> f64 {
        (self.next() >> 11) as f64 * f64::EPSILON - 1.0
    }
}

/// `n x n` matrix by rows.
fn matrix<T>(n: usize, mut entry: impl FnMut(usize, usize) -> T) -> Vec<T> {
    (0..n * n).map(|k| entry(k / n, k % n)).collect()
}

/// Lower triangular matrix with integers up to 3 in magnitude and the given diagonal.
fn integer_lower(rng: &mut Random, n: usize, diagonal: (i64, i64)) -> Vec<i64> {
    matrix(n, |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Greater => rng.integer(-3, 3),
        std::cmp::Ordering::Equal => rng.integer(diagonal.0, diagonal.1),
        std::cmp::Ordering::Less => 0,
    })
}

/// `V V^T` for the `n` rows of `v`.
fn gram(v: &[i64], n: usize) -> Vec<i64> {
    let k = v.len().checked_div(n).unwrap_or(0);
    matrix(n, |i, j| (0..k).map(|t| v[i * k + t] * v[j * k + t]).sum())
}

fn index(n: usize, order: StorageOrder, i: usize, j: usize) -> usize {
    match order {
        StorageOrder::RowMajor => i * n + j,
        StorageOrder::ColMajor => j * n + i,
    }
}

/// The lower triangle of a matrix by rows, stored in `order`, with NaN above the diagonal.
fn stored(a: &[f64], n: usize, order: StorageOrder) -> Vec<f64> {
    let mut out = vec![f64::NAN; n * n];
    for i in 0..n {
        for j in 0..=i {
            out[index(n, order, i, j)] = a[i * n + j];
        }
    }
    out
}

fn floats(a: &[i64]) -> Vec<f64> {
    a.iter().map(|&v| v as f64).collect()
}

fn factor(a: &[f64], n: usize) -> SpdFactor {
    SpdFactor::factor(a, n, StorageOrder::RowMajor).expect("definite matrix")
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// `80313433200 / (i + j + 1)`: the Hilbert matrix times the least common multiple of 1 to 27, so
/// that its entries are integers up to `n = 14`. It is positive definite for every `n`.
fn integer_hilbert(n: usize) -> Vec<f64> {
    matrix(n, |i, j| {
        let divisor = (i + j + 1) as u64;
        assert_eq!(80_313_433_200 % divisor, 0);
        (80_313_433_200 / divisor) as f64
    })
}

// In the next three tests every inner product, quotient and root is an integer below 2^53.

#[test]
fn integer_factors_are_exact_in_both_orders() {
    let mut rng = Random(1);
    for n in 0..=40 {
        let l = integer_lower(&mut rng, n, (1, 4));
        let a = floats(&gram(&l, n));
        for order in ORDERS {
            let a = stored(&a, n, order);
            let f = SpdFactor::factor(&a[..], n, order).expect("definite matrix");
            assert_eq!((f.dimension(), f.shift()), (n, 0.0));
            assert_eq!(f.lower(StorageOrder::RowMajor), floats(&l), "n = {n}");
            let by_columns = matrix(n, |i, j| l[j * n + i] as f64);
            assert_eq!(f.lower(StorageOrder::ColMajor), by_columns, "n = {n}");
            let moved = SpdFactor::factor(a, n, order).expect("definite matrix");
            assert_eq!(bits(&moved.lower(order)), bits(&f.lower(order)), "n = {n}");
        }
    }
}

#[test]
fn integer_solutions_are_exact_in_both_orders() {
    let mut rng = Random(2);
    for n in 0..=40 {
        let l = integer_lower(&mut rng, n, (1, 4));
        let a = gram(&l, n);
        let f = factor(&floats(&a), n);
        for nrhs in 0..=3 {
            let x: Vec<i64> = (0..n * nrhs).map(|_| rng.integer(-9, 9)).collect();
            let transposed = matrix(n, |i, j| l[j * n + i]);
            for order in ORDERS {
                let at = |i: usize, r: usize| match order {
                    StorageOrder::RowMajor => i * nrhs + r,
                    StorageOrder::ColMajor => r * n + i,
                };
                let times_x = |m: &[i64]| {
                    let mut b = vec![0.0; n * nrhs];
                    for r in 0..nrhs {
                        for i in 0..n {
                            let sum: i64 = (0..n).map(|j| m[i * n + j] * x[at(j, r)]).sum();
                            b[at(i, r)] = sum as f64;
                        }
                    }
                    b
                };
                let mut b = times_x(&l);
                f.forward(&mut b, nrhs, order).expect("finite solution");
                assert_eq!(b, floats(&x), "forward, n = {n}");
                let mut b = times_x(&transposed);
                f.backward(&mut b, nrhs, order).expect("finite solution");
                assert_eq!(b, floats(&x), "backward, n = {n}");
                let mut b = times_x(&a);
                f.solve(&mut b, nrhs, order).expect("finite solution");
                assert_eq!(b, floats(&x), "solve, n = {n}");
            }
        }
    }
}

#[test]
fn inverse_of_a_unimodular_matrix_is_exact() {
    let mut rng = Random(3);
    for n in 0..=16 {
        let l = integer_lower(&mut rng, n, (1, 1));
        let a = gram(&l, n);
        let inverse = factor(&floats(&a), n).inverse().expect("finite inverse");
        assert!(
            inverse
                .iter()
                .all(|v| v.fract() == 0.0 && v.abs() < 2f64.powi(53))
        );
        let product: Vec<i128> = matrix(n, |i, j| {
            (0..n)
                .map(|k| i128::from(a[i * n + k]) * inverse[k * n + j] as i128)
                .sum()
        });
        assert_eq!(product, matrix(n, |i, j| i128::from(i == j)), "n = {n}");
    }
}

#[test]
fn the_factor_of_a_scaled_matrix_is_the_scaled_factor() {
    // `A 2^e` over the whole exponent range, subnormal numbers included.
    let l = integer_lower(&mut Random(4), 6, (1, 4));
    let a = floats(&gram(&l, 6));
    for e in (-1074..=1016).step_by(2) {
        let scaled: Vec<f64> = a.iter().map(|&v| ldexp_f64(v, e)).collect();
        let want: Vec<f64> = l.iter().map(|&v| ldexp_f64(v as f64, e / 2)).collect();
        assert_eq!(
            factor(&scaled, 6).lower(StorageOrder::RowMajor),
            want,
            "e = {e}"
        );
    }
    // `D A D` with a diagonal of powers of two.
    let mut rng = Random(5);
    for n in [1, 2, 7, 23] {
        let a = definite(&mut rng, n, 0.0);
        let d: Vec<i32> = (0..n).map(|_| rng.integer(-200, 200) as i32).collect();
        let scaled = matrix(n, |i, j| ldexp_f64(a[i * n + j], d[i] + d[j]));
        let l = factor(&a, n).lower(StorageOrder::RowMajor);
        let want = matrix(n, |i, j| ldexp_f64(l[i * n + j], d[i]));
        let got = factor(&scaled, n).lower(StorageOrder::RowMajor);
        assert_eq!(bits(&got), bits(&want), "n = {n}");
    }
}

/// Random positive definite matrix, with the diagonal scaled by up to `10^-grade`.
fn definite(rng: &mut Random, n: usize, grade: f64) -> Vec<f64> {
    let v: Vec<f64> = (0..n * n).map(|_| rng.signed()).collect();
    let scale: Vec<f64> = (0..n)
        .map(|i| 10f64.powf(-grade * i as f64 / n as f64))
        .collect();
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = if i == j { 1e-6 } else { 0.0 };
            for k in 0..n {
                sum += v[i * n + k] * v[j * n + k];
            }
            a[i * n + j] = sum * scale[i] * scale[j];
            a[j * n + i] = a[i * n + j];
        }
    }
    a
}

/// `c - sum_k x_k y_k`, rounded once.
fn exact_residual(c: f64, x: &[f64], y: &[f64]) -> f64 {
    let left: Vec<f64> = x.iter().map(|v| -v).chain([c]).collect();
    let right: Vec<f64> = y.iter().copied().chain([1.0]).collect();
    exact_dot_f64(&left, &right)
}

#[test]
fn residuals_stay_within_the_stated_bounds() {
    let mut rng = Random(6);
    let mut cases = vec![(integer_hilbert(12), 12, 0.0)];
    for n in [3, 10, 33, 100] {
        cases.push((definite(&mut rng, n, 0.0), n, 0.0));
        cases.push((definite(&mut rng, n, 12.0), n, 0.0));
        cases.push((definite(&mut rng, n, 0.0), n, 0.1));
    }
    for (a, n, shift) in cases {
        let f = SpdFactor::factor_with_shift(&a[..], n, StorageOrder::RowMajor, shift)
            .expect("definite matrix");
        let m = matrix(n, |i, j| a[i * n + j] + if i == j { shift } else { 0.0 });
        let l = f.lower(StorageOrder::RowMajor);
        let row = |i: usize| &l[i * n..(i + 1) * n];
        for i in 0..n {
            for j in 0..=i {
                let error = exact_residual(m[i * n + j], row(i), row(j)).abs();
                let bound = 4.0 * U * (m[i * n + i] * m[j * n + j]).sqrt();
                assert!(error <= bound, "n = {n}, ({i}, {j}): {error:e} > {bound:e}");
            }
        }
        let b: Vec<f64> = (0..n).map(|_| rng.signed()).collect();
        let mut x = b.clone();
        f.solve(&mut x, 1, StorageOrder::ColMajor)
            .expect("finite solution");
        let mut y = vec![0.0; n];
        for i in 0..n {
            for j in 0..=i {
                y[j] += (l[i * n + j] * x[i]).abs();
            }
        }
        for i in 0..n {
            let error = exact_residual(b[i], &m[i * n..(i + 1) * n], &x).abs();
            let bound = 8.0 * U * (0..=i).map(|j| l[i * n + j].abs() * y[j]).sum::<f64>();
            assert!(error <= bound, "n = {n}, row {i}: {error:e} > {bound:e}");
        }
    }
}

#[test]
fn determinant_of_an_integer_matrix() {
    let mut rng = Random(7);
    for n in 1..=12 {
        let l = integer_lower(&mut rng, n, (1, 4));
        let det: i64 = (0..n).map(|j| l[j * n + j].pow(2)).product();
        let got = factor(&floats(&gram(&l, n)), n).log_det();
        let want = ln_certified(det as f64);
        // Every logarithm is off by at most 0.52 ULP, and all of them have one sign.
        assert!(
            (got - want).abs() <= 4.0 * U * want,
            "n = {n}: {got} {want}"
        );
    }
}

#[test]
fn a_pivot_that_is_not_positive_is_an_error_with_its_column_and_value() {
    let pivot = |a: &[f64], n: usize| {
        let mut found = ORDERS.map(|order| {
            match SpdFactor::factor(stored(a, n, order), n, order).expect_err("no factor") {
                SpdFactorError::Pivot { column, value } => (column, value),
                other => panic!("{other}"),
            }
        });
        found.sort_by(|a, b| a.1.total_cmp(&b.1));
        let [(column, value), second] = found;
        assert_eq!((column, value.to_bits()), (second.0, second.1.to_bits()));
        (column, value)
    };
    assert_eq!(pivot(&[1.0, 1.0, 1.0, 1.0], 2), (1, 0.0));
    assert_eq!(pivot(&[1.0, 2.0, 2.0, 1.0], 2), (1, -3.0));
    assert_eq!(pivot(&[-1.0], 1), (0, -1.0));
    assert_eq!(pivot(&[0.0], 1), (0, 0.0));
    assert_eq!(pivot(&[f64::INFINITY], 1), (0, f64::INFINITY));
    let (column, value) = pivot(&[1.0, 0.0, f64::NAN, 1.0], 2);
    assert!(column == 1 && value.is_nan());
    let (column, value) = pivot(&[1.0, 0.0, f64::INFINITY, 1.0], 2);
    assert!(column == 1 && !(value.is_finite() && value > 0.0));
}

#[test]
fn the_first_shift_that_works_is_used() {
    let singular = [1.0, 1.0, 1.0, 1.0];
    for order in ORDERS {
        let f = SpdFactor::factor_with_shifts(&singular, 2, order, &[0.0, -0.5, 3.0, 8.0])
            .expect("definite with 3");
        assert_eq!(f.shift(), 3.0);
        assert_eq!(f.lower(order)[0], 2.0);
        let one = SpdFactor::factor_with_shift(singular, 2, order, 3.0).expect("definite");
        assert_eq!(bits(&f.lower(order)), bits(&one.lower(order)));
        let last = SpdFactor::factor_with_shifts(&singular, 2, order, &[0.0, -4.0]);
        let last = last.expect_err("no shift is large enough");
        assert_eq!(
            last,
            SpdFactorError::Pivot {
                column: 0,
                value: -3.0
            }
        );
        let none = SpdFactor::factor_with_shifts(&singular, 2, order, &[]);
        assert_eq!(none.expect_err("no shift"), SpdFactorError::Shape);
        let nan = SpdFactor::factor_with_shift(singular, 2, order, f64::NAN);
        assert!(matches!(nan, Err(SpdFactorError::Pivot { column: 0, value }) if value.is_nan()));
    }
}

#[test]
fn definiteness_is_proved_where_it_holds_and_never_elsewhere() {
    let proves = |a: &[f64], n: usize, shift: f64| {
        let [by_rows, by_columns] = ORDERS.map(|order| {
            proves_positive_definite(stored(a, n, order), n, order, shift).expect("square matrix")
        });
        assert_eq!(by_rows, by_columns);
        by_rows
    };
    let mut rng = Random(8);
    for round in 0..200 {
        let n = 2 + round % 24;
        // `V V^T` with `n - 1` columns is singular, so `6 I + V V^T` has the smallest eigenvalue 6.
        let v: Vec<i64> = (0..n * (n - 1)).map(|_| rng.integer(-3, 3)).collect();
        let singular = gram(&v, n);
        let six = matrix(n, |i, j| singular[i * n + j] + if i == j { 6 } else { 0 });
        let (singular, six) = (floats(&singular), floats(&six));
        assert!(!proves(&singular, n, 0.0), "n = {n}");
        assert!(proves(&six, n, 0.0), "n = {n}");
        assert!(proves(&six, n, -6.0 + 1e-9), "n = {n}");
        assert!(!proves(&six, n, -6.0), "n = {n}");
        assert!(!proves(&six, n, f64::NAN), "n = {n}");
        let d: Vec<i32> = (0..n).map(|_| rng.integer(-200, 200) as i32).collect();
        let scaled = |a: &[f64]| matrix(n, |i, j| ldexp_f64(a[i * n + j], d[i] + d[j]));
        assert!(proves(&scaled(&six), n, 0.0), "n = {n}");
        assert!(!proves(&scaled(&singular), n, 0.0), "n = {n}");
    }
    assert!(!proves(&[f64::INFINITY], 1, 0.0));
    assert!(!proves(&[1.0, 0.0, f64::NAN, 1.0], 2, 0.0));
    assert!(proves(&[], 0, 0.0));
}

#[test]
fn compensated_tier_proves_ill_conditioned_spd_and_rejects_singular() {
    let mut rng = Random(11);
    for n in [256usize, 512] {
        // Exact rank-(n - 1) Gram matrix scaled by 1 / n (power of two, zero rounding error).
        // Every entry is exact in binary64, diagonal is ~2/3, and lambda_min == 0 exactly.
        let v: Vec<i64> = (0..n * (n - 1)).map(|_| rng.integer(-1, 1)).collect();
        let inv_n = 1.0 / (n as f64);
        let singular: Vec<f64> = gram(&v, n).into_iter().map(|x| x as f64 * inv_n).collect();
        let packed = pack_lower(&singular, n);

        // Strictly singular or slightly indefinite must never be proved definite.
        assert!(!proves_positive_definite(&singular, n, StorageOrder::RowMajor, 0.0).unwrap());
        assert!(!proves_positive_definite(&singular, n, StorageOrder::RowMajor, -1e-15).unwrap());
        assert!(!proves_positive_definite_packed(&packed, n, 0.0).unwrap());

        // Shift 5e-13 is strictly below Tier-1 plain Cholesky's ~0.405 n^2 u threshold
        // (~3e-12 at n = 256, ~1.2e-11 at n = 512) and well above Tier-2's ~3 sqrt(n) u bound.
        assert!(
            proves_positive_definite(&singular, n, StorageOrder::RowMajor, 5e-13).unwrap(),
            "tier-2 must certify n = {n} at shift 5e-13"
        );
        assert!(
            proves_positive_definite(&singular, n, StorageOrder::ColMajor, 5e-13).unwrap(),
            "tier-2 col-major must certify n = {n} at shift 5e-13"
        );
        assert!(
            proves_positive_definite_packed(&packed, n, 5e-13).unwrap(),
            "tier-2 packed must certify n = {n} at shift 5e-13"
        );
    }
}

#[test]
fn noise_floor_proof_handles_heterogeneous_diagonals_without_rounding_gap() {
    let mut rng = Random(12);
    let n = 32;
    let v: Vec<i64> = (0..n * (n - 1)).map(|_| rng.integer(-2, 2)).collect();
    let singular = floats(&gram(&v, n));
    let floor: Vec<f64> = (0..n).map(|j| 1.0 + (j as f64) * 0.25).collect();
    let exact_boundary = matrix(n, |i, j| {
        singular[i * n + j] + if i == j { floor[i] } else { 0.0 }
    });
    let strict_above = matrix(n, |i, j| {
        singular[i * n + j] + if i == j { floor[i] + 1e-8 } else { 0.0 }
    });

    for order in ORDERS {
        let b_stored = stored(&exact_boundary, n, order);
        let a_stored = stored(&strict_above, n, order);
        assert!(!proves_noise_floor(&b_stored, n, order, &floor).unwrap());
        assert!(proves_noise_floor(&a_stored, n, order, &floor).unwrap());
        assert_eq!(
            proves_noise_floor(&a_stored, n, order, &floor[..n - 1]),
            Err(SpdFactorError::Shape)
        );
    }
    let b_packed = pack_lower(&exact_boundary, n);
    let a_packed = pack_lower(&strict_above, n);
    assert!(!proves_noise_floor_packed(&b_packed, n, &floor).unwrap());
    assert!(proves_noise_floor_packed(&a_packed, n, &floor).unwrap());

    let mut bad_floor = floor.clone();
    bad_floor[5] = f64::NAN;
    assert!(!proves_noise_floor_packed(&a_packed, n, &bad_floor).unwrap());
    bad_floor[5] = f64::INFINITY;
    assert!(!proves_noise_floor_packed(&a_packed, n, &bad_floor).unwrap());
}

#[test]
fn condition_numbers() {
    let cond = |a: &[f64], n: usize| factor(a, n).cond_one_norm();
    assert_eq!(cond(&[], 0), 1.0);
    assert_eq!(cond(&[3.0], 1), 1.0);
    assert_eq!(cond(&matrix(5, |i, j| f64::from(i == j)), 5), 1.0);
    assert_eq!(cond(&[1.0, 0.0, 0.0, 4.0], 2), 4.0);
    // The inverse is [5, -2; -2, 4] / 16.
    assert_eq!(cond(&[4.0, 2.0, 2.0, 5.0], 2), 7.0 * 7.0 / 16.0);
    // The inverse of the Hilbert matrix has integer entries. The estimate finds the column of
    // the largest sum, and the solution has a relative error below `8 u n cond`.
    let exact = 29_070_279.0;
    let got = cond(&integer_hilbert(6), 6);
    assert!(
        (got - exact).abs() <= 8.0 * U * 6.0 * exact * exact,
        "{got}"
    );
}

#[test]
fn a_solution_that_is_not_finite_is_an_error() {
    let f = factor(&[4.0, 2.0, 2.0, 5.0], 2);
    for bad in [f64::NAN, f64::INFINITY] {
        for order in ORDERS {
            let solved = f.solve(&mut [bad, 0.0], 1, order);
            assert_eq!(solved, Err(SpdFactorError::NonFinite { index: 0 }));
        }
    }
    let small = factor(&[f64::MIN_POSITIVE], 1);
    let solved = small.solve(&mut [1.0, 1e300], 2, StorageOrder::RowMajor);
    assert_eq!(solved, Err(SpdFactorError::NonFinite { index: 1 }));
    let tiny = factor(&[f64::from_bits(1)], 1);
    assert_eq!(tiny.inverse(), Err(SpdFactorError::NonFinite { index: 0 }));
}

#[test]
fn lengths_that_do_not_fit_are_an_error() {
    for order in ORDERS {
        let short = SpdFactor::factor([1.0, 2.0, 3.0], 2, order);
        assert_eq!(short.expect_err("three entries"), SpdFactorError::Shape);
        let huge = SpdFactor::factor([], usize::MAX, order);
        assert_eq!(huge.expect_err("n * n overflows"), SpdFactorError::Shape);
        let proof = proves_positive_definite([1.0], 2, order, 0.0);
        assert_eq!(proof, Err(SpdFactorError::Shape));
        let f = factor(&[1.0, 0.0, 0.0, 1.0], 2);
        assert_eq!(f.solve(&mut [1.0; 3], 1, order), Err(SpdFactorError::Shape));
        assert_eq!(
            f.forward(&mut [1.0; 2], 2, order),
            Err(SpdFactorError::Shape)
        );
        assert_eq!(f.backward(&mut [], 1, order), Err(SpdFactorError::Shape));
    }
}

fn pack_lower(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rgsafemath_core::packed_lower_len(n).unwrap());
    for i in 0..n {
        for j in 0..=i {
            out.push(a[i * n + j]);
        }
    }
    out
}

#[test]
fn packed_factor_border_and_trsm_match_full_bit_for_bit() {
    use rgsafemath_core::{packed_lower_len, packed_trsm_dot2};

    assert_eq!(packed_lower_len(0), Some(0));
    assert_eq!(packed_lower_len(1), Some(1));
    assert_eq!(packed_lower_len(5), Some(15));
    assert_eq!(packed_lower_len(usize::MAX), None);

    let mut rng = Random(9);
    for &(n0, steps, shift) in &[
        (0usize, &[1usize, 7, 8, 9][..], 0.0),
        (3, &[1, 4, 1, 8, 13], 0.0),
        (7, &[1, 1, 6, 9], 1e-4),
        (8, &[3, 5, 11], 0.25),
        (15, &[2, 16, 17], 0.0),
    ] {
        let total: usize = n0 + steps.iter().sum::<usize>();
        let a = definite(&mut rng, total, 3.0);
        let a_packed = pack_lower(&a, total);

        let full = SpdFactor::factor_with_shift(&a, total, StorageOrder::RowMajor, shift)
            .expect("full definite");
        let full_packed =
            SpdFactor::factor_packed_with_shift(&a_packed, total, shift).expect("packed definite");
        assert_eq!(
            bits(&full_packed.lower(StorageOrder::RowMajor)),
            bits(&full.lower(StorageOrder::RowMajor))
        );
        assert_eq!(
            bits(&full_packed.lower_packed()),
            bits(&full.lower_packed())
        );
        assert_eq!(
            full_packed.cond_one_norm().to_bits(),
            full.cond_one_norm().to_bits()
        );
        assert_eq!(full_packed.log_det().to_bits(), full.log_det().to_bits());
        assert_eq!(
            proves_positive_definite_packed(&a_packed, total, shift).unwrap(),
            proves_positive_definite(&a, total, StorageOrder::RowMajor, shift).unwrap()
        );

        // Incremental bordering via `border` (alternating RowMajor/ColMajor) and `border_packed_tail`.
        let n0_len = packed_lower_len(n0).unwrap();
        let mut inc_blocks =
            SpdFactor::factor_packed_with_shift(&a_packed[..n0_len], n0, shift).expect("n0 block");
        let mut inc_tail =
            SpdFactor::factor_packed_with_shift(&a_packed[..n0_len], n0, shift).expect("n0 tail");

        let mut cur = n0;
        for (step_idx, &b) in steps.iter().enumerate() {
            let old_len = packed_lower_len(cur).unwrap();
            let new_len = packed_lower_len(cur + b).unwrap();
            let cross_order = ORDERS[step_idx % 2];
            let mut cross = vec![0.0; b * cur];
            for r in 0..b {
                for j in 0..cur {
                    let idx = match cross_order {
                        StorageOrder::RowMajor => r * cur + j,
                        StorageOrder::ColMajor => j * b + r,
                    };
                    cross[idx] = a[(cur + r) * total + j];
                }
            }
            let mut diag_packed = Vec::with_capacity(packed_lower_len(b).unwrap());
            for r in 0..b {
                for c in 0..=r {
                    diag_packed.push(a[(cur + r) * total + (cur + c)]);
                }
            }
            inc_blocks
                .border(&cross, &diag_packed, b, cross_order)
                .expect("border block");
            inc_tail
                .border_packed_tail(&a_packed[old_len..new_len], b)
                .expect("border tail");
            cur += b;
        }

        assert_eq!(inc_blocks.dimension(), total);
        assert_eq!(inc_tail.dimension(), total);
        assert_eq!(bits(&inc_blocks.lower_packed()), bits(&full.lower_packed()));
        assert_eq!(bits(&inc_tail.lower_packed()), bits(&full.lower_packed()));
        assert_eq!(
            inc_blocks.cond_one_norm().to_bits(),
            full.cond_one_norm().to_bits()
        );
        assert_eq!(
            inc_tail.cond_one_norm().to_bits(),
            full.cond_one_norm().to_bits()
        );
        assert_eq!(inc_blocks.log_det().to_bits(), full.log_det().to_bits());
        assert_eq!(inc_tail.log_det().to_bits(), full.log_det().to_bits());

        // Compare `packed_trsm_dot2` against `SpdFactor::{forward, backward}` bit for bit.
        let l_packed = full.lower_packed();
        for nrhs in [1usize, 3, 9] {
            let rhs: Vec<f64> = (0..total * nrhs).map(|_| rng.signed()).collect();
            for order in ORDERS {
                let mut ref_fwd = rhs.clone();
                let mut got_fwd = rhs.clone();
                full.forward(&mut ref_fwd, nrhs, order).unwrap();
                packed_trsm_dot2(false, &l_packed, total, &mut got_fwd, nrhs, order).unwrap();
                assert_eq!(
                    bits(&got_fwd),
                    bits(&ref_fwd),
                    "packed forward {total}/{nrhs}"
                );

                let mut ref_bwd = rhs.clone();
                let mut got_bwd = rhs.clone();
                full.backward(&mut ref_bwd, nrhs, order).unwrap();
                packed_trsm_dot2(true, &l_packed, total, &mut got_bwd, nrhs, order).unwrap();
                assert_eq!(
                    bits(&got_bwd),
                    bits(&ref_bwd),
                    "packed backward {total}/{nrhs}"
                );

                let mut ref_sol = rhs.clone();
                let mut inc_sol = rhs.clone();
                full.solve(&mut ref_sol, nrhs, order).unwrap();
                inc_blocks.solve(&mut inc_sol, nrhs, order).unwrap();
                assert_eq!(
                    bits(&inc_sol),
                    bits(&ref_sol),
                    "bordered solve {total}/{nrhs}"
                );
            }
        }
    }

    // Pivot failure during bordering must leave the factor completely intact.
    let base = [4.0, 2.0, 5.0];
    let mut f = SpdFactor::factor_packed(base, 2).unwrap();
    let snap_l = f.lower_packed();
    let snap_cond = f.cond_one_norm().to_bits();
    let bad_err = f.border_packed_tail(&[2.0, 1.0, 0.5], 1).unwrap_err();
    assert!(matches!(bad_err, SpdFactorError::Pivot { column: 2, .. }));
    assert_eq!(f.dimension(), 2);
    assert_eq!(bits(&f.lower_packed()), bits(&snap_l));
    assert_eq!(f.cond_one_norm().to_bits(), snap_cond);

    // Zero diagonal in packed_trsm_dot2 returns Pivot error without mutating x.
    let mut x = [3.0, 4.0];
    let trsm_err = packed_trsm_dot2(
        false,
        &[2.0, 1.0, 0.0],
        2,
        &mut x,
        1,
        StorageOrder::ColMajor,
    )
    .unwrap_err();
    assert_eq!(
        trsm_err,
        SpdFactorError::Pivot {
            column: 1,
            value: 0.0
        }
    );
    assert_eq!(x, [3.0, 4.0]);
}

/// Cholesky factor by rows from ordinary sums, as another library would make it.
fn plain_factor(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            let rest = a[i * n + j] - sum;
            l[i * n + j] = if i == j {
                rest.sqrt()
            } else {
                rest / l[j * n + j]
            };
        }
    }
    l
}

#[test]
fn a_factor_that_is_taken_over_gives_the_same_bits() {
    let mut rng = Random(21);
    for n in [0, 1, 2, 7, 8, 9, 16, 33, 70] {
        let own = factor(&definite(&mut rng, n, 3.0), n);
        let b: Vec<f64> = (0..9 * n).map(|_| rng.signed()).collect();
        let results = |f: &SpdFactor| {
            let mut out = vec![vec![f.log_det()], f.inverse().unwrap(), f.lower_packed()];
            for solve in [SpdFactor::forward, SpdFactor::backward, SpdFactor::solve] {
                let mut x = b.clone();
                solve(f, &mut x, 9, StorageOrder::RowMajor).unwrap();
                out.push(x);
            }
            out.iter().map(|x| bits(x)).collect::<Vec<_>>()
        };
        let by_rows = own.lower(StorageOrder::RowMajor);
        for order in ORDERS {
            // NaN above the diagonal, which is not read.
            let taken = SpdFactor::from_lower(stored(&by_rows, n, order), n, order).unwrap();
            assert_eq!((taken.dimension(), taken.shift()), (n, 0.0));
            assert_eq!(results(&taken), results(&own), "n = {n}");
        }
        let taken = SpdFactor::from_lower_packed(own.lower_packed(), n).unwrap();
        assert_eq!(results(&taken), results(&own), "packed, n = {n}");
    }
}

#[test]
fn solutions_with_a_foreign_factor_stay_within_the_stated_bound() {
    let mut rng = Random(22);
    for n in [3, 10, 33, 100] {
        let l = plain_factor(&definite(&mut rng, n, 6.0), n);
        let f = SpdFactor::from_lower(&l, n, StorageOrder::RowMajor).unwrap();
        let b: Vec<f64> = (0..n).map(|_| rng.signed()).collect();
        let mut x = b.clone();
        f.solve(&mut x, 1, StorageOrder::ColMajor).unwrap();
        // `L^T x` as an unevaluated sum of two numbers, and with magnitudes.
        let mut y = vec![[0.0; 2]; n];
        let mut y_abs = vec![0.0; n];
        for j in 0..n {
            let column: Vec<f64> = (j..n).map(|i| l[i * n + j]).collect();
            let high = exact_dot_f64(&column, &x[j..]);
            y[j] = [high, -exact_residual(high, &column, &x[j..])];
            y_abs[j] = column.iter().zip(&x[j..]).map(|(l, x)| (l * x).abs()).sum();
        }
        for i in 0..n {
            let row = &l[i * n..=i * n + i];
            let [left, right]: [Vec<f64>; 2] = [
                row.iter().flat_map(|&l| [l, l]).collect(),
                y[..=i].iter().flatten().copied().collect(),
            ];
            let error = exact_residual(b[i], &left, &right).abs();
            let bound = 5.0
                * U
                * row
                    .iter()
                    .zip(&y_abs)
                    .map(|(l, y)| l.abs() * y)
                    .sum::<f64>();
            assert!(error <= bound, "n = {n}, row {i}: {error:e} > {bound:e}");
        }
    }
}

#[test]
fn a_foreign_factor_with_a_bad_entry_is_an_error_with_its_place() {
    let l = [2.0, 0.0, 0.0, 1.0, 2.0, 0.0, -1.0, 1.0, 3.0];
    for order in ORDERS {
        let refused = |i: usize, j: usize, value: f64| {
            let mut bad = l;
            bad[i * 3 + j] = value;
            let full = SpdFactor::from_lower(stored(&bad, 3, order), 3, order);
            let packed = SpdFactor::from_lower_packed(pack_lower(&bad, 3), 3);
            (full.unwrap_err(), packed.unwrap_err())
        };
        for value in [0.0, -0.0, -2.0, f64::INFINITY] {
            let want = SpdFactorError::Pivot { column: 1, value };
            assert_eq!(refused(1, 1, value), (want, want));
        }
        assert!(matches!(
            refused(2, 2, f64::NAN),
            (SpdFactorError::Pivot { column: 2, value }, _) if value.is_nan()
        ));
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let want = SpdFactorError::NonFinite {
                index: index(3, order, 2, 1),
            };
            let want_packed = SpdFactorError::NonFinite { index: 4 };
            assert_eq!(refused(2, 1, value), (want, want_packed));
        }
        for (len, n) in [(8, 3), (0, usize::MAX)] {
            let short = SpdFactor::from_lower(&l[..len], n, order);
            assert_eq!(short.unwrap_err(), SpdFactorError::Shape);
        }
    }
    for (len, n) in [(5, 3), (0, usize::MAX)] {
        let short = SpdFactor::from_lower_packed(&l[..len], n);
        assert_eq!(short.unwrap_err(), SpdFactorError::Shape);
    }
}

#[test]
fn a_factor_that_is_taken_over_can_be_bordered() {
    let mut rng = Random(23);
    let shift = 0.5;
    for (n, b) in [(1, 1), (6, 3), (8, 8), (21, 12)] {
        let total = n + b;
        let a = definite(&mut rng, total, 1.0);
        // The shift belongs to the matrix here, because the factor does not know it.
        let m = matrix(total, |i, j| {
            a[i * total + j] + if i == j { shift } else { 0.0 }
        });
        let whole = factor(&m, total);
        let packed = pack_lower(&m, total);
        let split = n * (n + 1) / 2;
        let leading =
            SpdFactor::factor_packed_with_shift(&pack_lower(&a, total)[..split], n, shift)
                .unwrap()
                .lower_packed();
        let mut taken = SpdFactor::from_lower_packed(leading, n).unwrap();
        taken.border_packed_tail(&packed[split..], b).unwrap();
        assert_eq!(bits(&taken.lower_packed()), bits(&whole.lower_packed()));
        assert!(taken.cond_one_norm() <= whole.cond_one_norm() * (1.0 + 1e-9));
    }
}

#[test]
fn condition_numbers_without_the_matrix() {
    let taken = |a: &[f64], n: usize| {
        let lower = factor(a, n).lower(StorageOrder::RowMajor);
        SpdFactor::from_lower(lower, n, StorageOrder::RowMajor).unwrap()
    };
    assert_eq!(taken(&[], 0).cond_one_norm(), 1.0);
    assert_eq!(taken(&[4.0], 1).cond_one_norm(), 1.0);
    // The estimate finds the largest column of a matrix without negative entries.
    let small = taken(&[4.0, 2.0, 2.0, 5.0], 2).cond_one_norm();
    assert_eq!(small, 7.0 * 7.0 / 16.0);
    let mut rng = Random(24);
    for n in [3, 8, 9, 40, 100] {
        let hilbert = matrix(n, |i, j| {
            1.0 / (i + j + 1) as f64 + if i == j { 1e-6 } else { 0.0 }
        });
        let (own, other) = (factor(&hilbert, n), taken(&hilbert, n));
        let ratio = other.cond_one_norm() / own.cond_one_norm();
        assert!((ratio - 1.0).abs() < 1e-12, "n = {n}: {ratio}");
        let mixed = definite(&mut rng, n, 0.0);
        let (own, other) = (factor(&mixed, n), taken(&mixed, n));
        let ratio = other.cond_one_norm() / own.cond_one_norm();
        assert!(
            (1.0 / 3.0..1.0 + 1e-12).contains(&ratio),
            "n = {n}: {ratio}"
        );
    }
}

#[test]
fn the_bound_of_the_absolute_product() {
    assert_eq!(factor(&[], 0).abs_product_bound(), 0.0);
    // L = [2, 0, 0; 1, 2, 0; -1, 1, 3] has the column sums 4, 3, 3 and the row sums 2, 3, 5.
    let l = [2.0, 0.0, 0.0, 1.0, 2.0, 0.0, -1.0, 1.0, 3.0];
    let f = SpdFactor::from_lower(l, 3, StorageOrder::RowMajor).unwrap();
    let bound = f.abs_product_bound();
    assert!((20.0..20.0 * (1.0 + 16.0 * U)).contains(&bound), "{bound}");
    let mut rng = Random(25);
    for n in [1, 9, 40] {
        let f = factor(&definite(&mut rng, n, 2.0), n);
        let l = f.lower(StorageOrder::RowMajor);
        // The largest Rayleigh quotient of the power method is a lower bound of the norm.
        let mut x = vec![1.0; n];
        let mut norm = 0.0;
        for _ in 0..50 {
            let mut y = vec![0.0; n];
            for i in 0..n {
                for j in 0..=i {
                    y[j] += l[i * n + j].abs() * x[i];
                }
            }
            let z: Vec<f64> = (0..n)
                .map(|i| (0..=i).map(|j| l[i * n + j].abs() * y[j]).sum())
                .collect();
            norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
            x = z.iter().map(|v| v / norm).collect();
        }
        let bound = f.abs_product_bound();
        assert!(bound >= norm * (1.0 - 1e-12), "n = {n}: {bound} {norm}");
        assert!(
            bound <= n as f64 * norm * (1.0 + 1e-12),
            "n = {n}: {bound} {norm}"
        );
    }
}

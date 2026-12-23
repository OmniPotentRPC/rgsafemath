// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Contract of the public symmetric factor: both storage orders, the empty and
//! 1 by 1 matrices, non-finite entries, a semidefinite pivot, a pivot that is
//! positive in exact arithmetic and not in binary64, and scaling by every
//! finite power of two whose products stay exact.

use rgsafemath_core::{SpdFactor, SpdFactorError, StorageOrder, Sum2, ldexp_f64, ln_certified};

fn entry(factor: &SpdFactor, i: usize, j: usize) -> f64 {
    let n = factor.dimension();
    let index = match factor.order() {
        StorageOrder::RowMajor => i * n + j,
        StorageOrder::ColMajor => j * n + i,
    };
    factor.lower()[index]
}

fn bits(x: f64) -> u64 {
    x.to_bits()
}

#[test]
fn both_orders_factor_the_lower_triangle_and_ignore_the_upper() {
    let row = [4.0, 99.0, 2.0, 5.0];
    let col = [4.0, 2.0, 77.0, 5.0];
    let row_factor = SpdFactor::factor(&row, 2, StorageOrder::RowMajor).expect("row factor");
    let col_factor = SpdFactor::factor(&col, 2, StorageOrder::ColMajor).expect("column factor");
    assert_eq!(row_factor.lower(), &[2.0, 0.0, 1.0, 2.0]);
    assert_eq!(col_factor.lower(), &[2.0, 1.0, 0.0, 2.0]);
    assert_eq!(
        entry(&row_factor, 1, 0).to_bits(),
        entry(&col_factor, 1, 0).to_bits()
    );
    assert_eq!(entry(&row_factor, 0, 1), 0.0);
    assert_eq!(entry(&col_factor, 0, 1), 0.0);
}

#[test]
fn empty_matrix_has_determinant_one_and_no_condition() {
    for order in [StorageOrder::RowMajor, StorageOrder::ColMajor] {
        let factor = SpdFactor::factor(&[], 0, order).expect("empty factor");
        assert_eq!(factor.dimension(), 0);
        assert_eq!(factor.log_det(), 0.0);
        assert!(factor.proves_positive_definite());
        assert!(factor.lambda_min_lower().is_none());
        assert!(factor.scale().is_none());
        assert!(matches!(factor.cond_one_norm(), Err(SpdFactorError::Shape)));
        let mut x = [];
        factor.solve(&[], &mut x, 0, order).expect("empty solve");
        factor.forward(&[], &mut x).expect("empty forward");
        factor.backward(&[], &mut x).expect("empty backward");
        factor.inverse(&mut [], order).expect("empty inverse");
        let mut buffer = [];
        let into = SpdFactor::factor_into(&mut buffer, 0, order).expect("empty into");
        assert_eq!(into.log_det(), 0.0);
    }
}

#[test]
fn one_by_one_square_root_solve_and_eigenvalue_are_exact() {
    let factor = SpdFactor::factor(&[4.0], 1, StorageOrder::RowMajor).expect("1x1");
    assert_eq!(factor.lower(), &[2.0]);
    assert_eq!(factor.shift(), 0.0);
    assert_eq!(factor.lambda_min_lower(), Some(4.0));
    assert!(factor.proves_positive_definite());
    assert_eq!(factor.cond_one_norm().expect("cond"), 1.0);
    let mut x = [0.0];
    factor
        .solve(&[4.0], &mut x, 1, StorageOrder::ColMajor)
        .expect("solve");
    assert_eq!(x, [1.0]);
    let mut inverse = [0.0];
    factor
        .inverse(&mut inverse, StorageOrder::RowMajor)
        .expect("inverse");
    assert_eq!(inverse, [0.25]);
    let mut acc = Sum2::new();
    let ln2 = ln_certified(2.0);
    acc.add(ln2);
    acc.add(ln2);
    assert_eq!(bits(factor.log_det()), bits(acc.value()));
}

#[test]
fn powers_of_two_cover_the_finite_exponent_range() {
    for e in -1074..=1023 {
        let diag = ldexp_f64(1.0, e);
        let factor = SpdFactor::factor(&[diag], 1, StorageOrder::ColMajor)
            .unwrap_or_else(|err| panic!("1x1 exponent {e} failed: {err}"));
        let root = factor.lower()[0];
        assert!(root.is_finite() && root > 0.0, "e={e}");
        if e % 2 == 0 {
            assert_eq!(bits(root), bits(ldexp_f64(1.0, e / 2)), "e={e}");
        }
        assert_eq!(bits(root), bits(diag.sqrt()), "e={e}");
    }

    for e in (-1074..=1021).step_by(2) {
        let s = ldexp_f64(1.0, e);
        let half = ldexp_f64(1.0, e / 2);
        let (l00, l10, l11) = (2.0 * half, half, 2.0 * half);
        let row = [4.0 * s, 99.0, 2.0 * s, 5.0 * s];
        let col = [4.0 * s, 2.0 * s, 77.0, 5.0 * s];
        for (matrix, order) in [(row, StorageOrder::RowMajor), (col, StorageOrder::ColMajor)] {
            let factor = SpdFactor::factor(&matrix, 2, order)
                .unwrap_or_else(|err| panic!("scaled 2x2 exponent {e} {order:?} failed: {err}"));
            assert_eq!(bits(entry(&factor, 0, 0)), bits(l00), "e={e} {order:?}");
            assert_eq!(bits(entry(&factor, 1, 0)), bits(l10), "e={e} {order:?}");
            assert_eq!(bits(entry(&factor, 1, 1)), bits(l11), "e={e} {order:?}");
            assert_eq!(entry(&factor, 0, 1), 0.0, "e={e} {order:?}");
        }
    }
}

#[test]
fn non_finite_and_semidefinite_pivots_name_the_column() {
    match SpdFactor::factor(&[1.0, 1.0, 1.0, 1.0], 2, StorageOrder::RowMajor) {
        Err(SpdFactorError::Pivot {
            pivot,
            value,
            bound,
        }) => {
            assert_eq!(pivot, 1);
            assert_eq!(value, 0.0);
            assert_eq!(bound, 0.0);
        }
        other => panic!("semidefinite: {other:?}"),
    }
    match SpdFactor::factor(&[1.0, 2.0, 2.0, 1.0], 2, StorageOrder::ColMajor) {
        Err(SpdFactorError::Pivot {
            pivot,
            value,
            bound,
        }) => {
            assert_eq!((pivot, value, bound), (1, -3.0, 0.0));
        }
        other => panic!("indefinite: {other:?}"),
    }
    match SpdFactor::factor(&[-1.0], 1, StorageOrder::RowMajor) {
        Err(SpdFactorError::Pivot {
            pivot,
            value,
            bound,
        }) => {
            assert_eq!((pivot, value, bound), (0, -1.0, 0.0));
        }
        other => panic!("negative: {other:?}"),
    }
    let nan = f64::NAN;
    match SpdFactor::factor(&[1.0, nan, nan, 1.0], 2, StorageOrder::RowMajor) {
        Err(SpdFactorError::Pivot {
            pivot,
            value,
            bound,
        }) => {
            assert_eq!(pivot, 0);
            assert!(value.is_nan());
            assert_eq!(bound, 1.0);
        }
        other => panic!("nan: {other:?}"),
    }
    match SpdFactor::factor(&[f64::INFINITY], 1, StorageOrder::ColMajor) {
        Err(SpdFactorError::Pivot {
            pivot,
            value,
            bound,
        }) => {
            assert_eq!(pivot, 0);
            assert_eq!(value, f64::INFINITY);
            assert_eq!(bound, f64::MAX);
        }
        other => panic!("infinity: {other:?}"),
    }
    match SpdFactor::factor(
        &[1.0, f64::INFINITY, f64::INFINITY, 1.0],
        2,
        StorageOrder::ColMajor,
    ) {
        Err(SpdFactorError::Pivot {
            pivot,
            value,
            bound,
        }) => {
            assert_eq!(pivot, 0);
            assert_eq!(value, f64::INFINITY);
            assert_eq!(bound, 1.0);
        }
        other => panic!("infinite off-diagonal: {other:?}"),
    }
    assert!(matches!(
        SpdFactor::factor(&[1.0, 2.0, 3.0], 2, StorageOrder::RowMajor),
        Err(SpdFactorError::Shape)
    ));
}

#[test]
fn hilbert_order_14_pivot_fails_although_the_matrix_is_positive_definite() {
    let n = 14;
    let mut row = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            row[i * n + j] = 1.0 / (i + j + 1) as f64;
        }
    }
    let mut col = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            col[j * n + i] = row[i * n + j];
        }
    }
    for (matrix, order) in [
        (&row, StorageOrder::RowMajor),
        (&col, StorageOrder::ColMajor),
    ] {
        match SpdFactor::factor(matrix, n, order) {
            Err(SpdFactorError::Pivot {
                pivot,
                value,
                bound,
            }) => {
                assert_eq!(pivot, 13, "{order:?}");
                assert!(!(value.is_finite() && value > 0.0), "{order:?} {value}");
                assert_eq!(bound, 0.0, "{order:?}");
            }
            other => panic!("Hilbert 14 {order:?}: {other:?}"),
        }
    }
}

#[test]
fn triangular_solves_inverse_and_several_right_hand_sides_are_exact() {
    let row = [4.0, 99.0, 2.0, 5.0];
    let factor = SpdFactor::factor(&row, 2, StorageOrder::RowMajor).expect("factor");
    let mut y = [0.0, 0.0];
    factor.forward(&[2.0, 1.0], &mut y).expect("forward");
    assert_eq!(y, [1.0, 0.0]);
    let mut x = [0.0, 0.0];
    factor.backward(&y, &mut x).expect("backward");
    assert_eq!(x, [0.5, 0.0]);

    let mut solved = [4.0, 2.0];
    factor
        .solve(&solved.clone(), &mut solved, 1, StorageOrder::RowMajor)
        .expect("aliased solve");
    assert_eq!(solved, [1.0, 0.0]);

    let rhs_row = [4.0, 8.0, 2.0, 4.0];
    let mut x_row = [0.0; 4];
    factor
        .solve(&rhs_row, &mut x_row, 2, StorageOrder::RowMajor)
        .expect("row rhs");
    assert_eq!(x_row, [1.0, 2.0, 0.0, 0.0]);
    let rhs_col = [4.0, 2.0, 8.0, 4.0];
    let mut x_col = [0.0; 4];
    factor
        .solve(&rhs_col, &mut x_col, 2, StorageOrder::ColMajor)
        .expect("column rhs");
    assert_eq!(x_col, [1.0, 0.0, 2.0, 0.0]);

    let mut inverse = [0.0; 4];
    factor
        .inverse(&mut inverse, StorageOrder::RowMajor)
        .expect("inverse");
    assert_eq!(inverse, [0.3125, -0.125, -0.125, 0.25]);
    assert_eq!(
        factor.cond_one_norm().expect("cond").to_bits(),
        3.0625f64.to_bits()
    );
    let mut acc = Sum2::new();
    let ln2 = ln_certified(2.0);
    for _ in 0..4 {
        acc.add(ln2);
    }
    assert_eq!(bits(factor.log_det()), bits(acc.value()));
    assert!(factor.proves_positive_definite());
    assert!(factor.lambda_min_lower().is_none());
}

#[test]
fn stated_shift_and_shift_ladder_return_the_shift_that_was_used() {
    let shifted =
        SpdFactor::factor_with_shift(&[1.0], 1, StorageOrder::RowMajor, 3.0).expect("shift");
    assert_eq!(shifted.shift(), 3.0);
    assert_eq!(shifted.lower(), &[2.0]);
    assert_eq!(shifted.lambda_min_lower(), Some(4.0));

    let reduced = SpdFactor::factor_with_shift(&[4.0], 1, StorageOrder::ColMajor, -3.0)
        .expect("negative shift");
    assert_eq!(reduced.lower(), &[1.0]);
    assert_eq!(reduced.lambda_min_lower(), Some(1.0));

    let (used_factor, used) =
        SpdFactor::factor_with_shifts(&[0.0], 1, StorageOrder::RowMajor, &[0.0, -1.0, 4.0])
            .expect("ladder");
    assert_eq!(used, 4.0);
    assert_eq!(used_factor.shift(), 4.0);
    assert_eq!(used_factor.lower(), &[2.0]);
    assert!(matches!(
        SpdFactor::factor_with_shifts(&[0.0], 1, StorageOrder::RowMajor, &[]),
        Err(SpdFactorError::Shape)
    ));
    assert!(matches!(
        SpdFactor::factor_with_shifts(&[0.0], 1, StorageOrder::RowMajor, &[0.0, -1.0]),
        Err(SpdFactorError::Pivot { .. })
    ));
    assert!(matches!(
        SpdFactor::factor_with_shift(&[1.0], 1, StorageOrder::RowMajor, f64::NAN),
        Err(SpdFactorError::Pivot { value, .. }) if value.is_nan()
    ));
}

#[test]
fn in_place_factor_replaces_the_lower_triangle_and_zeros_the_upper() {
    let mut row = [4.0, 99.0, 2.0, 5.0];
    let factor = SpdFactor::factor_into(&mut row, 2, StorageOrder::RowMajor).expect("into");
    assert_eq!(row, [2.0, 0.0, 1.0, 2.0]);
    assert_eq!(factor.lower(), &row);
    let mut col = [4.0, 2.0, 77.0, 5.0];
    let factor = SpdFactor::factor_into(&mut col, 2, StorageOrder::ColMajor).expect("into col");
    assert_eq!(col, [2.0, 1.0, 0.0, 2.0]);
    assert_eq!(factor.lower(), &col);
}

#[test]
fn diagonal_equilibration_preserves_the_solution_and_the_eigenvalue() {
    let a = [1.0, 0.0, 0.0, 4.0];
    let plain = SpdFactor::factor(&a, 2, StorageOrder::RowMajor).expect("plain");
    let scaled = SpdFactor::factor_equilibrated(&a, 2, StorageOrder::RowMajor, 0.0, 8, 1e-12)
        .expect("equilibrated");
    assert!(scaled.scale().is_some());
    let mut x = [0.0; 2];
    scaled
        .solve(&[1.0, 4.0], &mut x, 1, StorageOrder::ColMajor)
        .expect("solve");
    assert_eq!(x, [1.0, 1.0]);
    assert_eq!(scaled.lambda_min_lower(), Some(1.0));
    assert!(scaled.proves_positive_definite());
    assert!(scaled.log_det().is_finite());
    let mut acc = Sum2::new();
    acc.add(ln_certified(1.0));
    acc.add(ln_certified(1.0));
    let ln2 = ln_certified(2.0);
    acc.add(ln2);
    acc.add(ln2);
    assert_eq!(bits(plain.log_det()), bits(acc.value()));
    assert_eq!(
        plain.cond_one_norm().expect("cond").to_bits(),
        4.0f64.to_bits()
    );
    assert_eq!(
        scaled.cond_one_norm().expect("scaled cond").to_bits(),
        4.0f64.to_bits()
    );
}

#[test]
fn identity_condition_is_one() {
    let mut a = [0.0; 9];
    for i in 0..3 {
        a[i * 3 + i] = 1.0;
    }
    let factor = SpdFactor::factor(&a, 3, StorageOrder::RowMajor).expect("identity");
    assert!(factor.proves_positive_definite());
    assert_eq!(factor.lambda_min_lower(), Some(1.0));
    assert_eq!(factor.cond_one_norm().expect("cond"), 1.0);
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Public behavior of the assignment solver, including permutations recorded from anneal.

use rgsafemath_algo::assignment::{
    AssignmentConfig, AssignmentError, AssignmentWork, Certificate, Detail, Guard, NonFinite,
    Objective, SHORTEST_PATH_FROM, Solver, Stall, minimum_cost_assignment, solve_assignment,
};

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    *state
}

fn integer_costs(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n * n).map(|_| (lcg(&mut state) % 7) as f64).collect()
}

fn flat_costs(n: usize) -> Vec<f64> {
    vec![1.0; n * n]
}

fn cluster_costs(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut next = || (lcg(&mut state) % 1000) as f64 / 50.0;
    let mut points = vec![[0.0; 3]; n];
    for point in &mut points {
        for axis in point.iter_mut() {
            *axis = next();
        }
    }
    if n > 2 {
        points[1] = points[0];
    }
    if n > 5 {
        points[4] = points[3];
    }
    let mut costs = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            let mut squared = 0.0;
            for (left, right) in points[row].iter().zip(points[column]) {
                let delta = *left - right;
                squared += delta * delta;
            }
            costs[row * n + column] = squared;
        }
    }
    costs
}

fn near_costs(n: usize, seed: u64) -> Vec<f64> {
    let mut costs = integer_costs(n, seed);
    for (index, cost) in costs.iter_mut().enumerate() {
        *cost += index as f64 * 1.0e-12;
    }
    costs
}

fn sym_rows(n: usize, seed: u64) -> Vec<f64> {
    let mut costs = integer_costs(n, seed);
    if n > 1 {
        for column in 0..n {
            costs[n + column] = costs[column];
        }
    }
    costs
}

fn parse_perm(text: &str) -> Vec<usize> {
    if text.is_empty() {
        return Vec::new();
    }
    text.split(',').map(|part| part.parse().unwrap()).collect()
}

#[test]
fn recorded_anneal_permutations_match() {
    let fixture = include_str!("anneal_recorded.txt");
    let mut cases = 0usize;
    for line in fixture.lines() {
        let mut kind = "";
        let mut n = 0usize;
        let mut seed = 0u64;
        let mut unique = false;
        let mut perm = Vec::new();
        let mut ssp = Vec::new();
        for token in line.split_whitespace() {
            if token == "CASE" {
                continue;
            }
            if let Some((key, value)) = token.split_once('=') {
                match key {
                    "n" => n = value.parse().unwrap(),
                    "seed" => seed = value.parse().unwrap(),
                    "unique" => unique = value == "1",
                    "perm" => perm = parse_perm(value),
                    "ssp" => ssp = parse_perm(value),
                    _ => {}
                }
            } else {
                kind = token;
            }
        }
        let costs = match kind {
            "integer" => integer_costs(n, seed),
            "flat" => flat_costs(n),
            "cluster" => cluster_costs(n, seed),
            "near" => near_costs(n, seed),
            "symrow" => sym_rows(n, seed),
            other => panic!("unknown kind {other}"),
        };
        let preserve = AssignmentConfig::default().with_guard(Guard::Preserve);
        let got = solve_assignment(&costs, n, n, &preserve).unwrap();
        assert_eq!(got.columns, perm, "{kind} n={n} seed={seed} preserve");
        assert_eq!(got.rows, (0..n).collect::<Vec<_>>());
        assert!(got.unique.is_none());
        assert!(got.certificate.is_none());
        let expect_solver = if n >= SHORTEST_PATH_FROM {
            Solver::ShortestPaths
        } else {
            Solver::KuhnMunkres
        };
        assert_eq!(got.solver, expect_solver, "{kind} n={n}");
        let repaired = solve_assignment(&costs, n, n, &AssignmentConfig::default()).unwrap();
        assert_eq!(
            repaired.columns, perm,
            "{kind} n={n} seed={seed} repair stays on the recorded permutation"
        );

        let paths = AssignmentConfig::default().with_solver(Solver::ShortestPaths);
        let scanned = solve_assignment(&costs, n, n, &paths).unwrap();
        assert_eq!(scanned.columns, ssp, "{kind} n={n} seed={seed} shortest");
        assert_eq!(scanned.solver, Solver::ShortestPaths);

        let detail = paths.with_detail(Detail::Uniqueness);
        let marked = solve_assignment(&costs, n, n, &detail).unwrap();
        assert_eq!(
            marked.unique,
            Some(unique),
            "{kind} n={n} seed={seed} unique"
        );
        if n >= SHORTEST_PATH_FROM {
            let default_unique = AssignmentConfig::default().with_detail(Detail::Uniqueness);
            let marked_default = solve_assignment(&costs, n, n, &default_unique).unwrap();
            assert_eq!(marked_default.unique, Some(unique));
        }
        cases += 1;
    }
    assert!(cases >= 70, "fixture shrunk to {cases}");
}

#[test]
fn exhaustive_square_and_rectangular_match_search() {
    let mut state = 0x51ed_u64;
    for rows in 0..=5 {
        for cols in 0..=5 {
            for _ in 0..8 {
                let mut costs = vec![0.0; rows * cols];
                for cost in &mut costs {
                    *cost = (lcg(&mut state) % 6) as f64;
                }
                for objective in [Objective::Minimize, Objective::Maximize] {
                    let config = AssignmentConfig::default().with_objective(objective);
                    let got = solve_assignment(&costs, rows, cols, &config).unwrap();
                    let want =
                        brute(&costs, rows, cols, objective, &vec![1u8; costs.len()]).unwrap();
                    assert!(valid_matching(
                        &got.rows,
                        &got.columns,
                        rows,
                        cols,
                        &vec![1; costs.len()]
                    ));
                    assert_eq!(
                        got.total.to_bits(),
                        want.to_bits(),
                        "rows {rows} cols {cols} {objective:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn feasible_forbidden_squares_match_on_both_orientations() {
    // Three feasible 3 by 3 problems. `+inf` is a forbidden pair.
    let problems = [
        (
            [
                0.0,
                f64::INFINITY,
                0.0,
                1.0,
                0.0,
                0.0,
                f64::INFINITY,
                f64::INFINITY,
                3.0,
            ],
            [0usize, 1, 2],
            3.0,
        ),
        (
            [0.0, 3.0, f64::INFINITY, 0.0, 0.0, 4.0, 4.0, 0.0, 2.0],
            [0, 1, 2],
            2.0,
        ),
        (
            [
                1.0,
                f64::INFINITY,
                3.0,
                f64::INFINITY,
                0.0,
                0.0,
                f64::INFINITY,
                f64::INFINITY,
                2.0,
            ],
            [0, 1, 2],
            3.0,
        ),
    ];
    let config = AssignmentConfig::default().with_non_finite(NonFinite::Forbid);
    for (costs, columns, total) in problems {
        let solved = solve_assignment(&costs, 3, 3, &config).unwrap();
        assert_eq!(solved.columns, columns);
        assert_eq!(solved.total, total);
        assert_eq!(solved.solver, Solver::ShortestPaths);
        let mut transposed = [0.0; 9];
        for row in 0..3 {
            for column in 0..3 {
                transposed[column * 3 + row] = costs[row * 3 + column];
            }
        }
        let flipped = solve_assignment(&transposed, 3, 3, &config).unwrap();
        assert_eq!(flipped.total, total);
        assert_eq!(flipped.solver, Solver::ShortestPaths);
        for row in 0..3 {
            assert_eq!(flipped.columns[solved.columns[row]], row);
        }
    }
}

#[test]
fn a_stalled_walk_falls_back_to_shortest_paths() {
    // The walk gives up. Shortest paths still returns this permutation.
    let costs = [
        1.0e20,
        -1.0e20,
        1.0e308,
        -1.0e300,
        -1.0e20,
        -1.0e300,
        -1.0e308,
        1.0,
        f64::MIN,
        1.0,
        1.0,
        -1.0e20,
        -1.0,
        1.0,
        -1.0e16,
        1.0e308,
        -1.0e300,
        f64::MIN_POSITIVE,
        f64::MIN,
        -1.0e20,
        1.0e20,
        f64::MIN,
        1.0e16,
        -1.0e20,
        -1.0e16,
    ];
    let expect = vec![4usize, 0, 2, 3, 1];
    let refuse = AssignmentConfig::default()
        .with_solver(Solver::KuhnMunkres)
        .with_stall(Stall::Refuse);
    assert_eq!(
        solve_assignment(&costs, 5, 5, &refuse).unwrap_err(),
        AssignmentError::Stalled
    );
    let fallback = refuse.with_stall(Stall::Fallback);
    let solved = solve_assignment(&costs, 5, 5, &fallback).unwrap();
    assert_eq!(solved.columns, expect);
    assert_eq!(solved.solver, Solver::ShortestPaths);
    assert_eq!(minimum_cost_assignment(&costs, 5).unwrap(), expect);
    let direct = AssignmentConfig::default().with_solver(Solver::ShortestPaths);
    assert_eq!(
        solve_assignment(&costs, 5, 5, &direct).unwrap().columns,
        expect
    );
}

#[test]
fn a_subnormal_beside_ten_is_not_overflow() {
    let sub = f64::from_bits(1);
    for tiny in [1.0e-30, sub] {
        let costs = [10.0, tiny, 10.0, 10.0, 10.0, 0.0];
        let solved = solve_assignment(&costs, 2, 3, &AssignmentConfig::default()).unwrap();
        assert!(solved.total.is_finite());
        assert!(solved.total.abs() < 1.0);
        assert_eq!(solved.columns, vec![1, 2]);
    }
}

#[test]
fn forbidden_pairs_match_search_and_reject_the_walk() {
    let mut state = 0xabc_u64;
    for rows in 1..=4 {
        for cols in 1..=4 {
            let mut costs = vec![0.0; rows * cols];
            let mut allowed = vec![1u8; costs.len()];
            for (index, cost) in costs.iter_mut().enumerate() {
                if lcg(&mut state).is_multiple_of(5) {
                    *cost = f64::INFINITY;
                    allowed[index] = 0;
                } else {
                    *cost = (lcg(&mut state) % 5) as f64;
                }
            }
            let config = AssignmentConfig::default().with_non_finite(NonFinite::Forbid);
            let result = solve_assignment(&costs, rows, cols, &config);
            let want = brute(&costs, rows, cols, Objective::Minimize, &allowed);
            match (result, want) {
                (Ok(got), Some(want)) => {
                    assert!(valid_matching(
                        &got.rows,
                        &got.columns,
                        rows,
                        cols,
                        &allowed
                    ));
                    assert_eq!(got.total.to_bits(), want.to_bits());
                    if rows != cols || allowed.contains(&0) {
                        assert_eq!(got.solver, Solver::ShortestPaths);
                    }
                }
                (Err(AssignmentError::Infeasible), None) => {}
                (other, want) => panic!("rows {rows} cols {cols}: {other:?} vs {want:?}"),
            }
            if rows != cols || allowed.contains(&0) {
                let walk = config.with_solver(Solver::KuhnMunkres);
                assert_eq!(
                    solve_assignment(&costs, rows, cols, &walk).unwrap_err(),
                    AssignmentError::Unsupported
                );
            }
        }
    }
}

#[test]
fn a_certificate_above_the_crossover_proves_the_matching() {
    let n = SHORTEST_PATH_FROM;
    let mut costs = vec![10.0; n * n];
    for index in 0..n {
        costs[index * n + index] = 0.0;
    }
    let config = AssignmentConfig::default().with_detail(Detail::Certificate);
    let solved = solve_assignment(&costs, n, n, &config).unwrap();
    assert_eq!(solved.columns, (0..n).collect::<Vec<_>>());
    assert_eq!(solved.unique, Some(true));
    assert_eq!(solved.solver, Solver::ShortestPaths);
    let certificate = solved.certificate.expect("certificate");
    assert!(certificate.certifies(&costs, n, n, &solved.rows, &solved.columns));
    let mut swapped = solved.columns.clone();
    swapped.swap(0, 1);
    assert!(!certificate.certifies(&costs, n, n, &solved.rows, &swapped));
}

#[test]
fn maximize_square_is_minimum_of_the_negated_matrix() {
    let costs = integer_costs(6, 19);
    let max = solve_assignment(
        &costs,
        6,
        6,
        &AssignmentConfig::default().with_objective(Objective::Maximize),
    )
    .unwrap();
    let negated: Vec<f64> = costs.iter().map(|cost| -cost).collect();
    let min = solve_assignment(&negated, 6, 6, &AssignmentConfig::default()).unwrap();
    assert_eq!(max.columns, min.columns);
    assert_eq!(max.solver, Solver::KuhnMunkres);
    assert_eq!(max.total.to_bits(), (-min.total).to_bits());
    let explicit = solve_assignment(
        &costs,
        6,
        6,
        &AssignmentConfig::default()
            .with_objective(Objective::Maximize)
            .with_solver(Solver::KuhnMunkres),
    )
    .unwrap();
    assert_eq!(explicit.columns, max.columns);
    assert_eq!(explicit.solver, Solver::KuhnMunkres);
}

#[test]
fn a_certificate_tracks_a_perturbation_and_the_transpose() {
    let n = 6;
    let mut costs = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            costs[row * n + column] = if row == column {
                0.0
            } else {
                3.0 + column as f64
            };
        }
    }
    let config = AssignmentConfig::default().with_detail(Detail::Certificate);
    let solved = solve_assignment(&costs, n, n, &config).unwrap();
    assert_eq!(solved.unique, Some(true));
    assert_eq!(solved.columns, (0..n).collect::<Vec<_>>());
    let certificate = solved.certificate.expect("certificate");
    assert!(certificate.certifies(&costs, n, n, &solved.rows, &solved.columns));
    assert_eq!(certificate.row_duals().len(), n);
    assert_eq!(certificate.column_duals().len(), n);

    let mut moved = costs.clone();
    moved[1] += 0.25;
    assert!(certificate.certifies(&moved, n, n, &solved.rows, &solved.columns));
    moved[0] += 10.0;
    assert!(!certificate.certifies(&moved, n, n, &solved.rows, &solved.columns));

    let mut swapped = solved.columns.clone();
    swapped.swap(0, 1);
    assert!(!certificate.certifies(&costs, n, n, &solved.rows, &swapped));

    let mut transposed = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            transposed[column * n + row] = costs[row * n + column];
        }
    }
    let inverse_rows: Vec<usize> = solved.columns.clone();
    let inverse_cols: Vec<usize> = solved.rows.clone();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&row| inverse_rows[row]);
    let rows: Vec<usize> = order.iter().map(|&index| inverse_rows[index]).collect();
    let cols: Vec<usize> = order.iter().map(|&index| inverse_cols[index]).collect();
    assert!(
        certificate
            .transposed()
            .certifies(&transposed, n, n, &rows, &cols)
    );
}

#[test]
fn work_reuse_matches_a_fresh_solve_on_a_perturbation() {
    let base = cluster_costs(12, 4);
    let mut perturbed = base.clone();
    perturbed[3] += 0.5;
    let mut transposed = vec![0.0; base.len()];
    for row in 0..12 {
        for column in 0..12 {
            transposed[column * 12 + row] = perturbed[row * 12 + column];
        }
    }
    let config = AssignmentConfig::default().with_detail(Detail::Certificate);
    let mut work = AssignmentWork::new();
    let first = work.solve(&base, 12, 12, &config).unwrap();
    let second = work.solve(&perturbed, 12, 12, &config).unwrap();
    let third = work.solve(&transposed, 12, 12, &config).unwrap();
    assert_eq!(
        first.columns,
        solve_assignment(&base, 12, 12, &config).unwrap().columns
    );
    assert_eq!(
        second.columns,
        solve_assignment(&perturbed, 12, 12, &config)
            .unwrap()
            .columns
    );
    assert_eq!(
        third.columns,
        solve_assignment(&transposed, 12, 12, &config)
            .unwrap()
            .columns
    );
    let wide = integer_costs(9, 3);
    let mut rectangular = Vec::new();
    for row in 0..9 {
        rectangular.extend_from_slice(&wide[row * 9..row * 9 + 5]);
    }
    let again = work.solve(&rectangular, 9, 5, &config).unwrap();
    assert_eq!(again.rows.len(), 5);
    assert_eq!(
        again.columns,
        solve_assignment(&rectangular, 9, 5, &config)
            .unwrap()
            .columns
    );
}

#[test]
fn extreme_scales_terminate_with_a_typed_result() {
    // Both off-diagonal entries sit far below the walk tolerance of 1e-9.
    // Preserve keeps that coarser matching. Repair takes the diagonal.
    let tiny = [5.0e-320, 1.0e-300, 1.0e-300, 5.0e-320];
    let preserve = AssignmentConfig::default().with_guard(Guard::Preserve);
    let solved = solve_assignment(&tiny, 2, 2, &preserve).unwrap();
    assert_eq!(solved.columns, vec![1, 0]);
    let tied: f64 = 1.0e-300 + 1.0e-300;
    assert_eq!(solved.total.to_bits(), tied.to_bits());
    let repaired = solve_assignment(&tiny, 2, 2, &AssignmentConfig::default()).unwrap();
    assert_eq!(repaired.columns, vec![0, 1]);
    assert_eq!(repaired.solver, Solver::ShortestPaths);
    let diagonal: f64 = 5.0e-320 + 5.0e-320;
    assert_eq!(repaired.total.to_bits(), diagonal.to_bits());

    let mixed = [1.0e300, 1.0, 1.0, 1.0e300];
    let solved = solve_assignment(&mixed, 2, 2, &AssignmentConfig::default()).unwrap();
    assert_eq!(solved.columns, vec![1, 0]);
    assert_eq!(solved.total, 2.0);

    let overflow = [1.0e308, 1.0e308, 1.0e308, 1.0e308];
    let solved = solve_assignment(&overflow, 2, 2, &AssignmentConfig::default()).unwrap();
    assert_eq!(solved.columns, vec![1, 0]);
    assert!(solved.total.is_infinite());
    assert_eq!(minimum_cost_assignment(&overflow, 2).unwrap(), vec![1, 0]);

    let mut huge = vec![0.0; 20 * 20];
    for (index, cost) in huge.iter_mut().enumerate() {
        *cost = if index % 3 == 0 { 1.0e-300 } else { 1.0e300 };
    }
    let result = solve_assignment(&huge, 20, 20, &AssignmentConfig::default());
    assert!(matches!(
        result,
        Ok(_) | Err(AssignmentError::Overflow) | Err(AssignmentError::Stalled)
    ));
}

#[test]
fn shape_and_non_finite_errors_name_the_first_entry() {
    assert_eq!(
        solve_assignment(&[0.0, 1.0], 2, 2, &AssignmentConfig::default()).unwrap_err(),
        AssignmentError::Shape
    );
    assert_eq!(
        solve_assignment(&[1.0, f64::NAN], 1, 2, &AssignmentConfig::default()).unwrap_err(),
        AssignmentError::NonFinite { index: 1 }
    );
    let forbid = AssignmentConfig::default().with_non_finite(NonFinite::Forbid);
    assert_eq!(
        solve_assignment(&[f64::INFINITY, 0.0, 0.0, 1.0], 2, 2, &forbid)
            .unwrap()
            .columns,
        vec![1, 0]
    );
    assert_eq!(
        solve_assignment(&[f64::NEG_INFINITY, 0.0], 1, 2, &forbid).unwrap_err(),
        AssignmentError::NonFinite { index: 0 }
    );
    assert_eq!(
        solve_assignment(&[], 0, 4, &AssignmentConfig::default())
            .unwrap()
            .total,
        0.0
    );
    let empty = solve_assignment(
        &[],
        0,
        3,
        &AssignmentConfig::default().with_solver(Solver::KuhnMunkres),
    )
    .unwrap();
    assert!(empty.columns.is_empty());
    assert_eq!(empty.total, 0.0);
    assert_eq!(empty.solver, Solver::KuhnMunkres);
}

#[test]
fn the_walk_tolerance_can_miss_the_optimum() {
    let tiny = [0.0, 1.0e-12, 1.0e-12, 0.0];
    let preserve = AssignmentConfig::default()
        .with_solver(Solver::KuhnMunkres)
        .with_guard(Guard::Preserve);
    let walk = solve_assignment(&tiny, 2, 2, &preserve).unwrap();
    let paths = solve_assignment(
        &tiny,
        2,
        2,
        &AssignmentConfig::default().with_solver(Solver::ShortestPaths),
    )
    .unwrap();
    assert_eq!(walk.columns, vec![1, 0]);
    assert_eq!(walk.total, 2.0e-12);
    assert_eq!(walk.solver, Solver::KuhnMunkres);
    assert_eq!(paths.columns, vec![0, 1]);
    assert_eq!(paths.total, 0.0);
    assert_eq!(paths.solver, Solver::ShortestPaths);
    let repaired = solve_assignment(
        &tiny,
        2,
        2,
        &AssignmentConfig::default().with_solver(Solver::KuhnMunkres),
    )
    .unwrap();
    assert_eq!(repaired.columns, paths.columns);
    assert_eq!(repaired.total, 0.0);
    assert_eq!(repaired.solver, Solver::ShortestPaths);

    let mut heavy = vec![0.0; 16];
    for (index, cost) in heavy.iter_mut().enumerate() {
        *cost = (index % 7) as f64;
    }
    heavy[0] = 1.0e100;
    let walk = solve_assignment(
        &heavy,
        4,
        4,
        &AssignmentConfig::default().with_guard(Guard::Preserve),
    )
    .unwrap();
    let paths = solve_assignment(
        &heavy,
        4,
        4,
        &AssignmentConfig::default().with_solver(Solver::ShortestPaths),
    )
    .unwrap();
    assert_eq!(walk.columns, vec![3, 2, 1, 0]);
    assert_eq!(walk.total, 16.0);
    assert_eq!(walk.solver, Solver::KuhnMunkres);
    assert_eq!(paths.columns, vec![1, 3, 0, 2]);
    assert_eq!(paths.total, 2.0);
    let repaired = solve_assignment(&heavy, 4, 4, &AssignmentConfig::default()).unwrap();
    assert_eq!(repaired.columns, paths.columns);
    assert_eq!(repaired.total, 2.0);
    assert_eq!(repaired.solver, Solver::ShortestPaths);
    assert_eq!(minimum_cost_assignment(&heavy, 4).unwrap(), paths.columns);
}

#[test]
fn a_walk_that_stops_honours_both_stall_settings() {
    // Both large signs make a reduced cost overflow, so the walk stops.
    // The shortest-path scan stops on the same input, and anneal returns no permutation.
    let costs = [1.0e308, -1.0e308, 1.0e308, -1.0e308];
    let refuse = AssignmentConfig::default()
        .with_solver(Solver::KuhnMunkres)
        .with_stall(Stall::Refuse);
    assert_eq!(
        solve_assignment(&costs, 2, 2, &refuse).unwrap_err(),
        AssignmentError::Stalled
    );
    let fallback = refuse.with_stall(Stall::Fallback);
    assert_eq!(
        solve_assignment(&costs, 2, 2, &fallback).unwrap_err(),
        AssignmentError::Overflow
    );
}

#[test]
fn stored_duals_do_not_follow_a_later_shift() {
    let n = 6;
    let mut costs = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            costs[row * n + column] = if row == column {
                0.0
            } else {
                3.0 + column as f64
            };
        }
    }
    let config = AssignmentConfig::default().with_detail(Detail::Certificate);
    let solved = solve_assignment(&costs, n, n, &config).unwrap();
    let certificate = solved.certificate.expect("certificate");
    let mut shifted = costs.clone();
    for cost in &mut shifted {
        *cost += 1.0;
    }
    let again = solve_assignment(&shifted, n, n, &config).unwrap();
    assert_eq!(again.columns, solved.columns);
    assert!(again.certificate.expect("shifted").certifies(
        &shifted,
        n,
        n,
        &again.rows,
        &again.columns
    ));
    assert!(!certificate.certifies(&shifted, n, n, &solved.rows, &solved.columns));
}

#[test]
fn the_walk_does_not_certify_without_separation() {
    let flat = vec![1.0; 16];
    let config = AssignmentConfig::default().with_detail(Detail::Certificate);
    let solved = solve_assignment(&flat, 4, 4, &config).unwrap();
    assert_eq!(solved.unique, Some(false));
    assert!(solved.certificate.is_none());
    assert_eq!(solved.solver, Solver::KuhnMunkres);

    let n = 40;
    let mut costs = vec![1.0; n * n];
    for index in 0..n {
        costs[index * n + index] = 0.0;
    }
    costs[1] = 3.0e-8;
    costs[n] = 0.0;
    let solved = solve_assignment(&costs, n, n, &config).unwrap();
    assert_eq!(solved.solver, Solver::KuhnMunkres);
    assert_eq!(solved.unique, Some(true));
    assert!(solved.certificate.is_none());
    assert_eq!(solved.total, 0.0);
}

#[test]
fn the_walk_certifies_above_the_crossover_when_separated() {
    let n = SHORTEST_PATH_FROM;
    let mut costs = vec![10.0; n * n];
    for index in 0..n {
        costs[index * n + index] = 0.0;
    }
    let config = AssignmentConfig::default()
        .with_solver(Solver::KuhnMunkres)
        .with_detail(Detail::Certificate);
    let solved = solve_assignment(&costs, n, n, &config).unwrap();
    assert_eq!(solved.solver, Solver::KuhnMunkres);
    assert_eq!(solved.columns, (0..n).collect::<Vec<_>>());
    let certificate = solved.certificate.expect("certificate");
    assert!(certificate.certifies(&costs, n, n, &solved.rows, &solved.columns));
}

#[test]
fn matching_detail_reuses_the_output_buffers() {
    let costs = [0.0, 5.0, 7.0, 0.0];
    let certified = AssignmentConfig::default().with_detail(Detail::Certificate);
    let mut work = AssignmentWork::new();
    let mut out = work.solve(&costs, 2, 2, &certified).unwrap();
    assert!(out.unique.is_some());
    assert!(out.certificate.is_some());
    out.columns.reserve(64);
    let capacity = out.columns.capacity();
    work.solve_into(&costs, 2, 2, &AssignmentConfig::default(), &mut out)
        .unwrap();
    assert!(out.unique.is_none());
    assert!(out.certificate.is_none());
    assert!(out.columns.capacity() >= capacity);
    assert_eq!(out.columns, vec![0, 1]);
}

#[test]
fn a_power_of_two_scale_keeps_the_rectangular_permutation() {
    let small = [1.0, 4.0, 2.0, 8.0, 3.0, 0.0];
    let factor = 2f64.powi(200);
    let big: Vec<f64> = small.iter().map(|cost| cost * factor).collect();
    let config = AssignmentConfig::default();
    let low = solve_assignment(&small, 2, 3, &config).unwrap();
    let high = solve_assignment(&big, 2, 3, &config).unwrap();
    assert_eq!(high.columns, low.columns);
    assert_eq!(high.total.to_bits(), (low.total * factor).to_bits());
    let factor_hi = 2f64.powi(1020);
    let huge: Vec<f64> = small.iter().map(|cost| cost * factor_hi).collect();
    let high_hi = solve_assignment(&huge, 2, 3, &config).unwrap();
    assert_eq!(high_hi.columns, low.columns);
    assert_eq!(high_hi.total.to_bits(), (low.total * factor_hi).to_bits());
    let certified = config.with_detail(Detail::Certificate);
    let low_cert = solve_assignment(&small, 2, 3, &certified).unwrap();
    let high_cert = solve_assignment(&big, 2, 3, &certified).unwrap();
    let low_duals = low_cert.certificate.expect("low duals");
    let high_duals = high_cert.certificate.expect("high duals");
    for (low_dual, high_dual) in low_duals
        .row_duals()
        .iter()
        .chain(low_duals.column_duals())
        .zip(
            high_duals
                .row_duals()
                .iter()
                .chain(high_duals.column_duals()),
        )
    {
        assert_eq!(high_dual.to_bits(), (low_dual * factor).to_bits());
    }
    let huge_cert = solve_assignment(&huge, 2, 3, &certified).unwrap();
    let huge_duals = huge_cert.certificate.expect("scaled duals");
    for (low_dual, huge_dual) in low_duals
        .row_duals()
        .iter()
        .chain(low_duals.column_duals())
        .zip(
            huge_duals
                .row_duals()
                .iter()
                .chain(huge_duals.column_duals()),
        )
    {
        assert_eq!(huge_dual.to_bits(), (low_dual * factor_hi).to_bits());
    }
    // 1e-30 beside 10, and a range wide enough to flush under a full normalisation.
    let near = [10.0, 1.0e-30, 1.0e-30, 10.0, 0.0, 1.0];
    let near = solve_assignment(&near, 2, 3, &config).unwrap();
    assert!(near.total < 1.0);
    let wide = [1.0e300, 1.0e-300, 0.0, 1.0, 1.0, 1.0];
    let wide = solve_assignment(&wide, 2, 3, &config).unwrap();
    assert!(wide.total.is_finite());
    assert!(wide.total < 10.0);
    assert_ne!(wide.columns[0], 0);
}

#[test]
fn refuse_does_not_change_a_permutation_the_walk_returns() {
    let costs = flat_costs(4);
    let refused = AssignmentConfig::default().with_stall(Stall::Refuse);
    let fallback = AssignmentConfig::default();
    assert_eq!(
        solve_assignment(&costs, 4, 4, &refused).unwrap().columns,
        solve_assignment(&costs, 4, 4, &fallback).unwrap().columns
    );
}

fn valid_matching(
    rows: &[usize],
    columns: &[usize],
    n_rows: usize,
    n_cols: usize,
    allowed: &[u8],
) -> bool {
    if rows.len() != columns.len() || rows.len() != n_rows.min(n_cols) {
        return false;
    }
    let mut seen_rows = vec![false; n_rows];
    let mut seen_cols = vec![false; n_cols];
    for (&row, &column) in rows.iter().zip(columns.iter()) {
        if row >= n_rows || column >= n_cols || seen_rows[row] || seen_cols[column] {
            return false;
        }
        if allowed[row * n_cols + column] == 0 {
            return false;
        }
        seen_rows[row] = true;
        seen_cols[column] = true;
    }
    let mut ordered = true;
    for pair in rows.windows(2) {
        ordered &= pair[0] < pair[1];
    }
    ordered
}

fn brute(
    costs: &[f64],
    rows: usize,
    cols: usize,
    objective: Objective,
    allowed: &[u8],
) -> Option<f64> {
    if rows.min(cols) == 0 {
        return Some(0.0);
    }
    let mut best = None;
    if rows <= cols {
        choose_columns(
            costs,
            rows,
            cols,
            allowed,
            objective,
            0,
            &mut vec![false; cols],
            &mut vec![0; rows],
            &mut best,
        );
    } else {
        choose_rows(
            costs,
            rows,
            cols,
            allowed,
            objective,
            0,
            &mut vec![false; rows],
            &mut vec![0; cols],
            &mut best,
        );
    }
    best
}

fn consider(objective: Objective, total: f64, best: &mut Option<f64>) {
    match *best {
        None => *best = Some(total),
        Some(have) => {
            let improved = match objective {
                Objective::Minimize => total < have,
                Objective::Maximize => total > have,
            };
            if improved {
                *best = Some(total);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn choose_columns(
    costs: &[f64],
    rows: usize,
    cols: usize,
    allowed: &[u8],
    objective: Objective,
    row: usize,
    used: &mut [bool],
    chosen: &mut [usize],
    best: &mut Option<f64>,
) {
    if row == rows {
        let total: f64 = (0..rows).map(|row| costs[row * cols + chosen[row]]).sum();
        consider(objective, total, best);
        return;
    }
    for column in 0..cols {
        if used[column] || allowed[row * cols + column] == 0 {
            continue;
        }
        used[column] = true;
        chosen[row] = column;
        choose_columns(
            costs,
            rows,
            cols,
            allowed,
            objective,
            row + 1,
            used,
            chosen,
            best,
        );
        used[column] = false;
    }
}

#[allow(clippy::too_many_arguments)]
fn choose_rows(
    costs: &[f64],
    rows: usize,
    cols: usize,
    allowed: &[u8],
    objective: Objective,
    column: usize,
    used: &mut [bool],
    chosen: &mut [usize],
    best: &mut Option<f64>,
) {
    if column == cols {
        let total: f64 = (0..cols)
            .map(|column| costs[chosen[column] * cols + column])
            .sum();
        consider(objective, total, best);
        return;
    }
    for row in 0..rows {
        if used[row] || allowed[row * cols + column] == 0 {
            continue;
        }
        used[row] = true;
        chosen[column] = row;
        choose_rows(
            costs,
            rows,
            cols,
            allowed,
            objective,
            column + 1,
            used,
            chosen,
            best,
        );
        used[row] = false;
    }
}

fn assignment_cost(costs: &[f64], perm: &[usize]) -> f64 {
    perm.iter()
        .enumerate()
        .map(|(row, &column)| costs[row * perm.len() + column])
        .sum()
}

fn exhaustive_assignment(costs: &[f64], n: usize, maximize: bool) -> (Vec<usize>, f64) {
    #[allow(clippy::too_many_arguments)]
    fn walk(
        costs: &[f64],
        n: usize,
        row: usize,
        used: &mut [bool],
        chosen: &mut [usize],
        maximize: bool,
        best_cost: &mut f64,
        best_perm: &mut Vec<usize>,
    ) {
        if row == n {
            let total = assignment_cost(costs, chosen);
            let better = if maximize {
                total > *best_cost
            } else {
                total < *best_cost
            };
            if better {
                *best_cost = total;
                best_perm.clone_from_slice(chosen);
            }
            return;
        }
        for column in 0..n {
            if used[column] {
                continue;
            }
            used[column] = true;
            chosen[row] = column;
            walk(
                costs,
                n,
                row + 1,
                used,
                chosen,
                maximize,
                best_cost,
                best_perm,
            );
            used[column] = false;
        }
    }
    let mut best_cost = if maximize {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let mut best_perm = vec![0usize; n];
    let mut chosen = vec![0usize; n];
    let mut used = vec![false; n];
    walk(
        costs,
        n,
        0,
        &mut used,
        &mut chosen,
        maximize,
        &mut best_cost,
        &mut best_perm,
    );
    (best_perm, best_cost)
}

fn assert_shortest_is_optimal(costs: &[f64], n: usize, maximize: bool) {
    let config = if maximize {
        AssignmentConfig::default()
            .with_solver(Solver::ShortestPaths)
            .with_objective(Objective::Maximize)
    } else {
        AssignmentConfig::default().with_solver(Solver::ShortestPaths)
    };
    let solved = solve_assignment(costs, n, n, &config).unwrap();
    let (best_perm, best_cost) = exhaustive_assignment(costs, n, maximize);
    assert_eq!(
        solved.total.to_bits(),
        best_cost.to_bits(),
        "shortest paths {:?} cost {} exhaustive {:?} cost {}",
        solved.columns,
        solved.total,
        best_perm,
        best_cost
    );
}

#[test]
fn repair_fixes_coarse_tolerances_and_keeps_mixed_ties() {
    let mixed = [
        1.0, 0.0, 1.0e-12, 1.0e-12, 1.0e-12, 0.0, 0.0, 1.0e-12, 1.0e-12,
    ];
    let repaired = solve_assignment(&mixed, 3, 3, &AssignmentConfig::default()).unwrap();
    let preserved = solve_assignment(
        &mixed,
        3,
        3,
        &AssignmentConfig::default().with_guard(Guard::Preserve),
    )
    .unwrap();
    assert_eq!(repaired.columns, vec![2, 1, 0]);
    assert_eq!(repaired.solver, Solver::KuhnMunkres);
    assert_eq!(repaired.total, 2.0e-12);
    assert_eq!(preserved.columns, repaired.columns);

    let mut several = vec![0.0; 16];
    for (index, cost) in several.iter_mut().enumerate() {
        *cost = (index % 5) as f64;
    }
    several[0] = 1.0e300;
    several[6] = 1.0e300;
    several[11] = 1.0e100;
    let paths = solve_assignment(
        &several,
        4,
        4,
        &AssignmentConfig::default().with_solver(Solver::ShortestPaths),
    )
    .unwrap();
    let repaired = solve_assignment(&several, 4, 4, &AssignmentConfig::default()).unwrap();
    assert_eq!(repaired.columns, paths.columns);
    assert_eq!(repaired.solver, Solver::ShortestPaths);
    assert_shortest_is_optimal(&several, 4, false);

    for (label, tiny) in [
        ("1e-12", [0.0, 1.0e-12, 1.0e-12, 0.0]),
        ("1e-100", [0.0, 1.0e-100, 1.0e-100, 0.0]),
        (
            "subnormal",
            [0.0, f64::from_bits(1), f64::from_bits(1), 0.0],
        ),
    ] {
        let repaired = solve_assignment(&tiny, 2, 2, &AssignmentConfig::default()).unwrap();
        assert_eq!(repaired.columns, vec![0, 1], "{label}");
        assert_eq!(repaired.total, 0.0, "{label}");
        assert_eq!(repaired.solver, Solver::ShortestPaths, "{label}");
        assert_shortest_is_optimal(&tiny, 2, false);
    }

    let mut negative = vec![1.0; 9];
    for (index, cost) in negative.iter_mut().enumerate() {
        *cost = -((index % 4) as f64);
    }
    negative[0] = -1.0e100;
    let repaired = solve_assignment(&negative, 3, 3, &AssignmentConfig::default()).unwrap();
    let paths = solve_assignment(
        &negative,
        3,
        3,
        &AssignmentConfig::default().with_solver(Solver::ShortestPaths),
    )
    .unwrap();
    assert_eq!(repaired.columns, paths.columns);
    assert_eq!(repaired.total.to_bits(), paths.total.to_bits());
    assert_shortest_is_optimal(&negative, 3, false);

    let mut heavy = vec![0.0; 16];
    for (index, cost) in heavy.iter_mut().enumerate() {
        *cost = (index % 7) as f64;
    }
    heavy[0] = 1.0e100;
    let maximized = solve_assignment(
        &heavy,
        4,
        4,
        &AssignmentConfig::default().with_objective(Objective::Maximize),
    )
    .unwrap();
    assert_shortest_is_optimal(&heavy, 4, true);
    let paths = solve_assignment(
        &heavy,
        4,
        4,
        &AssignmentConfig::default()
            .with_objective(Objective::Maximize)
            .with_solver(Solver::ShortestPaths),
    )
    .unwrap();
    assert_eq!(
        maximized.total.to_bits(),
        paths.total.to_bits(),
        "maximize {:?} total {} shortest {:?} total {}",
        maximized.columns,
        maximized.total,
        paths.columns,
        paths.total
    );
}

#[test]
fn a_repaired_certificate_matches_the_guarded_solve() {
    let mut heavy = vec![0.0; 16];
    for (index, cost) in heavy.iter_mut().enumerate() {
        *cost = (index % 7) as f64;
    }
    heavy[0] = 1.0e100;
    let config = AssignmentConfig::default().with_detail(Detail::Certificate);
    let solved = solve_assignment(&heavy, 4, 4, &config).unwrap();
    assert_eq!(solved.solver, Solver::ShortestPaths);
    let again = solve_assignment(&heavy, 4, 4, &config).unwrap();
    assert_eq!(again.columns, solved.columns);
    if let Some(certificate) = &solved.certificate {
        assert_eq!(solved.unique, Some(true));
        assert!(certificate.certifies(&heavy, 4, 4, &solved.rows, &solved.columns));
        let mut swapped = solved.columns.clone();
        swapped.swap(0, 1);
        assert!(!certificate.certifies(&heavy, 4, 4, &solved.rows, &swapped));
    } else {
        assert_ne!(solved.unique, Some(true));
    }

    let n = 6;
    let mut diagonal = vec![3.0; n * n];
    for index in 0..n {
        diagonal[index * n + index] = 0.0;
    }
    let solved = solve_assignment(&diagonal, n, n, &config).unwrap();
    assert_eq!(solved.solver, Solver::KuhnMunkres);
    let certificate = solved.certificate.expect("walk certificate");
    assert!(certificate.certifies(&diagonal, n, n, &solved.rows, &solved.columns));
    let preserved = solve_assignment(&diagonal, n, n, &config.with_guard(Guard::Preserve)).unwrap();
    assert_eq!(preserved.columns, solved.columns);
    assert!(preserved.certificate.expect("preserve").certifies(
        &diagonal,
        n,
        n,
        &preserved.rows,
        &preserved.columns
    ));
}

#[test]
fn ordinary_squared_distances_keep_the_walk() {
    let preserve = AssignmentConfig::default().with_guard(Guard::Preserve);
    for n in [13usize, 38, 55, 80, 97] {
        let seeds = if n >= 80 { 8 } else { 24 };
        for seed in 0..seeds {
            let mut perturbed = cluster_costs(n, seed);
            for (index, cost) in perturbed.iter_mut().enumerate() {
                *cost += index as f64 * 1.0e-8;
            }
            let matrices = [
                cluster_costs(n, seed),
                sym_rows(n, seed.wrapping_add(3)),
                perturbed,
            ];
            for costs in matrices {
                let repaired = minimum_cost_assignment(&costs, n).unwrap();
                let walked = solve_assignment(&costs, n, n, &preserve).unwrap();
                if repaired != walked.columns {
                    panic!(
                        "n={n} seed={seed} repair {:?} cost {} walk {:?} cost {}",
                        repaired,
                        assignment_cost(&costs, &repaired),
                        walked.columns,
                        assignment_cost(&costs, &walked.columns)
                    );
                }
            }
        }
    }
}

#[test]
fn a_shape_error_leaves_the_previous_matching() {
    let costs = [0.0, 5.0, 7.0, 0.0];
    let mut work = AssignmentWork::new();
    let mut out = work
        .solve(&costs, 2, 2, &AssignmentConfig::default())
        .unwrap();
    let columns = out.columns.clone();
    let total = out.total;
    let err = work.solve_into(&[1.0, 2.0], 2, 2, &AssignmentConfig::default(), &mut out);
    assert_eq!(err, Err(AssignmentError::Shape));
    assert_eq!(out.columns, columns);
    assert_eq!(out.total, total);
}

#[test]
fn repair_keeps_a_residual_beside_equal_sentinels() {
    let preserve = AssignmentConfig::default().with_guard(Guard::Preserve);
    let paths = AssignmentConfig::default().with_solver(Solver::ShortestPaths);
    let costs = [
        0.0,
        1.0e100,
        1.0e100,
        99.71149999999997,
        0.0,
        1.0e100,
        1.0e100,
        143.2899,
        1.0e100,
    ];
    let walked = solve_assignment(&costs, 3, 3, &preserve).unwrap();
    let repaired = solve_assignment(&costs, 3, 3, &AssignmentConfig::default()).unwrap();
    let shortest = solve_assignment(&costs, 3, 3, &paths).unwrap();
    assert_eq!(walked.columns, vec![2, 0, 1]);
    assert_eq!(shortest.columns, vec![0, 1, 2]);
    assert_eq!(repaired.columns, shortest.columns);
    assert_eq!(repaired.solver, Solver::ShortestPaths);
    assert_eq!(repaired.total, shortest.total);

    let again = [
        0.0, 1.0e100, 1.0e100, 1.0e100, 1.0e100, 317.8787, 123.9244, 1.0e100, 0.0,
    ];
    let walked = solve_assignment(&again, 3, 3, &preserve).unwrap();
    let repaired = solve_assignment(&again, 3, 3, &AssignmentConfig::default()).unwrap();
    let shortest = solve_assignment(&again, 3, 3, &paths).unwrap();
    assert_eq!(walked.columns, vec![1, 2, 0]);
    assert_eq!(shortest.columns, vec![0, 2, 1]);
    assert_eq!(repaired.columns, shortest.columns);
    assert_eq!(repaired.total, shortest.total);
}

#[test]
fn repair_follows_an_overflowed_residual() {
    let huge = f64::MAX;
    let costs = [0.0, huge, huge, 0.0, huge, huge, 10.0, huge, huge];
    let preserve = AssignmentConfig::default().with_guard(Guard::Preserve);
    let paths = AssignmentConfig::default().with_solver(Solver::ShortestPaths);
    let walked = solve_assignment(&costs, 3, 3, &preserve).unwrap();
    let repaired = solve_assignment(&costs, 3, 3, &AssignmentConfig::default()).unwrap();
    let shortest = solve_assignment(&costs, 3, 3, &paths).unwrap();
    assert_eq!(walked.columns, vec![2, 1, 0]);
    assert_eq!(shortest.columns, vec![0, 1, 2]);
    assert!(!walked.total.is_finite());
    assert!(!shortest.total.is_finite());
    assert_eq!(repaired.columns, shortest.columns);
    assert_eq!(repaired.solver, Solver::ShortestPaths);
}

#[test]
fn repair_keeps_an_ordinary_near_tie_on_costs_near_one() {
    let tie = [1.0, 1.0 + 1.0e-12, 1.0 + 1.0e-12, 1.0];
    let preserve = AssignmentConfig::default().with_guard(Guard::Preserve);
    let walked = solve_assignment(&tie, 2, 2, &preserve).unwrap();
    let repaired = solve_assignment(&tie, 2, 2, &AssignmentConfig::default()).unwrap();
    assert_eq!(repaired.columns, walked.columns);
    assert_eq!(repaired.solver, Solver::KuhnMunkres);
    assert!(
        (repaired.total - walked.total).abs() <= 1.0e-9,
        "repair {} walk {}",
        repaired.total,
        walked.total
    );
}

#[test]
fn repair_handles_masked_moderate_and_tiny_sentinels() {
    let preserve = AssignmentConfig::default().with_guard(Guard::Preserve);
    let paths = AssignmentConfig::default().with_solver(Solver::ShortestPaths);
    for fill in [1.0e12, 1.0e15, 1.0e100] {
        let mut heavy = vec![0.0; 16];
        for (index, cost) in heavy.iter_mut().enumerate() {
            *cost = (index % 7) as f64;
        }
        heavy[0] = fill;
        let walked = solve_assignment(&heavy, 4, 4, &preserve).unwrap();
        let repaired = solve_assignment(&heavy, 4, 4, &AssignmentConfig::default()).unwrap();
        let shortest = solve_assignment(&heavy, 4, 4, &paths).unwrap();
        assert_eq!(walked.columns, vec![3, 2, 1, 0], "fill {fill}");
        assert_eq!(repaired.columns, shortest.columns, "fill {fill}");
        assert_eq!(repaired.total, 2.0, "fill {fill}");
        assert_eq!(
            brute(&heavy, 4, 4, Objective::Minimize, &[1; 16]).unwrap(),
            2.0
        );
    }

    let mut masked = vec![0.0; 16];
    for (index, cost) in masked.iter_mut().enumerate() {
        *cost = (index % 7) as f64;
    }
    let keep = [1usize, 3, 6, 7, 8, 9, 12, 14];
    for (index, cost) in masked.iter_mut().enumerate() {
        if !keep.contains(&index) {
            *cost = 1.0e100;
        }
    }
    let walked = solve_assignment(&masked, 4, 4, &preserve).unwrap();
    let repaired = solve_assignment(&masked, 4, 4, &AssignmentConfig::default()).unwrap();
    let shortest = solve_assignment(&masked, 4, 4, &paths).unwrap();
    let best = brute(&masked, 4, 4, Objective::Minimize, &[1; 16]).unwrap();
    assert!(walked.total > best, "walk {} best {best}", walked.total);
    assert_eq!(repaired.columns, shortest.columns);
    assert_eq!(repaired.total, best);
    assert!(best < 1.0e50, "masked optimum {best}");

    let mut dust = vec![1.0e-12; 9];
    for index in 0..3 {
        dust[index * 3 + index] = 0.0;
    }
    dust[1] = 1.0e100;
    let repaired = solve_assignment(&dust, 3, 3, &AssignmentConfig::default()).unwrap();
    let shortest = solve_assignment(&dust, 3, 3, &paths).unwrap();
    assert_eq!(repaired.columns, shortest.columns);
    assert_eq!(repaired.columns, vec![0, 1, 2]);
    assert_eq!(repaired.total, 0.0);

    let big = 1.0e308;
    let cover = [1.0, big, big, 2.0, big, big, 0.0, big, big];
    let walked = solve_assignment(&cover, 3, 3, &preserve).unwrap();
    let scanned = solve_assignment(&cover, 3, 3, &paths).unwrap();
    assert_eq!(scanned.columns, vec![0, 1, 2]);
    assert!(!scanned.total.is_finite());
    assert_eq!(walked.columns, vec![2, 1, 0]);
    assert!(!walked.total.is_finite());
    let wide = AssignmentConfig::default()
        .with_detail(Detail::Certificate)
        .with_solver(Solver::KuhnMunkres);
    let empty = solve_assignment(&[], 0, usize::MAX, &wide).unwrap();
    assert!(empty.columns.is_empty());
    assert_eq!(empty.total, 0.0);
    assert_eq!(empty.unique, Some(true));
    assert!(empty.certificate.is_none());
}

fn pair_cost(costs: &[f64], cols: usize, rows: &[usize], columns: &[usize]) -> f64 {
    rows.iter()
        .zip(columns)
        .map(|(&row, &column)| costs[row * cols + column])
        .sum()
}

fn write_reduced(
    costs: &mut [f64],
    cols: usize,
    row: usize,
    column: usize,
    row_dual: f64,
    col_dual: f64,
    reduced: f64,
) {
    costs[row * cols + column] = row_dual + col_dual + reduced;
}

fn filler_matrix(
    rows: usize,
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
) -> (Vec<f64>, f64) {
    let mut peak = 0.0_f64;
    for dual in row_duals.iter().chain(col_duals.iter()) {
        peak = peak.max(dual.abs());
    }
    let filler = 40.0_f64.max(4.0 * peak + 40.0);
    let mut costs = vec![filler; rows * cols];
    let matched = rows.min(cols);
    for index in 0..matched {
        write_reduced(
            &mut costs,
            cols,
            index,
            index,
            row_duals[index],
            col_duals[index],
            0.0,
        );
    }
    let slack = 1.0e-8 * (1.0 + filler);
    (costs, slack)
}

fn ordered_inverse(rows: &[usize], columns: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|&index| columns[index]);
    let out_rows = order.iter().map(|&index| columns[index]).collect();
    let out_cols = order.iter().map(|&index| rows[index]).collect();
    (out_rows, out_cols)
}

fn transpose_costs(costs: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut transposed = vec![0.0; costs.len()];
    for row in 0..rows {
        for column in 0..cols {
            transposed[column * rows + row] = costs[row * cols + column];
        }
    }
    transposed
}

#[test]
fn a_kuhn_munkres_certificate_matches_the_uniqueness_flag() {
    let near = [0.0, 1.0e-8, 1.0e-8, 0.0];
    let clear = [0.0, 1.0, 1.0, 0.0];
    for solver in [
        Solver::Crossover {
            from: SHORTEST_PATH_FROM,
        },
        Solver::KuhnMunkres,
        Solver::ShortestPaths,
    ] {
        let cert = AssignmentConfig::default()
            .with_solver(solver)
            .with_detail(Detail::Certificate);
        let uniq = cert.with_detail(Detail::Uniqueness);
        let certified = solve_assignment(&near, 2, 2, &cert).unwrap();
        let flagged = solve_assignment(&near, 2, 2, &uniq).unwrap();
        if matches!(solver, Solver::ShortestPaths) {
            assert_eq!(certified.unique, Some(false), "{solver:?}");
            assert_eq!(flagged.unique, Some(false), "{solver:?}");
            assert!(certified.certificate.is_none(), "{solver:?}");
        } else {
            assert_eq!(certified.unique, Some(true), "{solver:?}");
            assert_eq!(flagged.unique, Some(true), "{solver:?}");
            let certificate = certified.certificate.expect("separated certificate");
            assert!(
                certificate.certifies(&near, 2, 2, &certified.rows, &certified.columns),
                "{solver:?}"
            );
        }

        let certified = solve_assignment(&clear, 2, 2, &cert).unwrap();
        let flagged = solve_assignment(&clear, 2, 2, &uniq).unwrap();
        assert_eq!(certified.unique, Some(true), "{solver:?}");
        assert_eq!(flagged.unique, certified.unique, "{solver:?}");
        let certificate = certified.certificate.expect("clear certificate");
        assert!(certificate.certifies(&clear, 2, 2, &certified.rows, &certified.columns));
    }
}

#[test]
fn a_reused_certificate_rejects_a_cheaper_cycle() {
    let config = AssignmentConfig::default()
        .with_solver(Solver::ShortestPaths)
        .with_detail(Detail::Certificate);
    let mut base = vec![40.0; 9];
    for index in 0..3 {
        base[index * 3 + index] = 0.0;
    }
    let solved = solve_assignment(&base, 3, 3, &config).unwrap();
    assert_eq!(solved.columns, vec![0, 1, 2]);
    assert_eq!(solved.unique, Some(true));
    let certificate = solved.certificate.expect("base certificate");
    assert!(certificate.certifies(&base, 3, 3, &solved.rows, &solved.columns));
    let row_duals = certificate.row_duals();
    let col_duals = certificate.column_duals();
    let (mut attack, slack) = filler_matrix(3, 3, row_duals, col_duals);
    write_reduced(
        &mut attack,
        3,
        0,
        1,
        row_duals[0],
        col_duals[1],
        slack + 1.0e-9,
    );
    write_reduced(&mut attack, 3, 1, 2, row_duals[1], col_duals[2], -slack);
    write_reduced(&mut attack, 3, 2, 0, row_duals[2], col_duals[0], -slack);
    let identity = pair_cost(&attack, 3, &solved.rows, &solved.columns);
    let cycle = attack[1] + attack[5] + attack[6];
    assert!(cycle < identity, "cycle {cycle} identity {identity}");
    assert!(!certificate.certifies(&attack, 3, 3, &solved.rows, &solved.columns));
    let fresh = solve_assignment(&attack, 3, 3, &config).unwrap();
    assert!(
        fresh.total < identity,
        "fresh {} identity {identity}",
        fresh.total
    );
    let brute_cost = brute(&attack, 3, 3, Objective::Minimize, &[1; 9]).unwrap();
    assert!(brute_cost < identity);

    let flipped = transpose_costs(&base, 3, 3);
    let (inv_rows, inv_cols) = ordered_inverse(&solved.rows, &solved.columns);
    let transposed = certificate.transposed();
    assert!(transposed.certifies(&flipped, 3, 3, &inv_rows, &inv_cols));
    let flipped_attack = transpose_costs(&attack, 3, 3);
    assert!(!transposed.certifies(&flipped_attack, 3, 3, &inv_rows, &inv_cols));

    let wide = solve_assignment(&widen_base(), 3, 4, &config).unwrap();
    assert_eq!(wide.columns, vec![0, 1, 2]);
    let wide_cert = wide.certificate.expect("wide certificate");
    assert!(wide_cert.certifies(&widen_base(), 3, 4, &wide.rows, &wide.columns));
    let (mut wide_attack, wide_slack) =
        filler_matrix(3, 4, wide_cert.row_duals(), wide_cert.column_duals());
    let rd = wide_cert.row_duals().to_vec();
    let cd = wide_cert.column_duals().to_vec();
    write_reduced(&mut wide_attack, 4, 0, 1, rd[0], cd[1], wide_slack + 1.0e-9);
    write_reduced(&mut wide_attack, 4, 1, 2, rd[1], cd[2], -wide_slack);
    write_reduced(&mut wide_attack, 4, 2, 0, rd[2], cd[0], -wide_slack);
    let wide_identity = pair_cost(&wide_attack, 4, &wide.rows, &wide.columns);
    let wide_cycle = wide_attack[1] + wide_attack[6] + wide_attack[8];
    assert!(
        wide_cycle < wide_identity,
        "wide cycle {wide_cycle} id {wide_identity}"
    );
    assert!(!wide_cert.certifies(&wide_attack, 3, 4, &wide.rows, &wide.columns));
    let wide_fresh = solve_assignment(&wide_attack, 3, 4, &config).unwrap();
    assert!(wide_fresh.total < wide_identity);
    let tall_base = transpose_costs(&widen_base(), 3, 4);
    let (tall_rows, tall_cols) = ordered_inverse(&wide.rows, &wide.columns);
    assert!(
        wide_cert
            .transposed()
            .certifies(&tall_base, 4, 3, &tall_rows, &tall_cols)
    );
    let tall_attack = transpose_costs(&wide_attack, 3, 4);
    assert!(
        !wide_cert
            .transposed()
            .certifies(&tall_attack, 4, 3, &tall_rows, &tall_cols)
    );

    let (mut path, path_slack) = filler_matrix(3, 4, &rd, &cd);
    for index in 0..3 {
        write_reduced(&mut path, 4, index, index, rd[index], cd[index], path_slack);
    }
    write_reduced(&mut path, 4, 0, 1, rd[0], cd[1], -path_slack);
    write_reduced(&mut path, 4, 1, 2, rd[1], cd[2], -path_slack);
    write_reduced(&mut path, 4, 2, 3, rd[2], cd[3], 2.5 * path_slack);
    let path_identity = pair_cost(&path, 4, &wide.rows, &wide.columns);
    let path_other = path[1] + path[6] + path[11];
    assert!(
        path_other < path_identity,
        "path {path_other} identity {path_identity}"
    );
    assert!(!wide_cert.certifies(&path, 3, 4, &wide.rows, &wide.columns));
    let path_fresh = solve_assignment(&path, 3, 4, &config).unwrap();
    assert!(
        path_fresh.total < path_identity,
        "path fresh {}",
        path_fresh.total
    );
}

fn widen_base() -> Vec<f64> {
    let mut costs = vec![40.0; 12];
    for index in 0..3 {
        costs[index * 4 + index] = 0.0;
    }
    costs
}

#[test]
fn a_forbidden_pair_stays_out_of_the_certificate() {
    let config = AssignmentConfig::default()
        .with_solver(Solver::ShortestPaths)
        .with_detail(Detail::Certificate)
        .with_non_finite(NonFinite::Forbid);
    let mut costs = vec![40.0; 9];
    for index in 0..3 {
        costs[index * 3 + index] = 0.0;
    }
    costs[1] = f64::INFINITY;
    costs[5] = f64::INFINITY;
    costs[6] = f64::INFINITY;
    let solved = solve_assignment(&costs, 3, 3, &config).unwrap();
    assert_eq!(solved.columns, vec![0, 1, 2]);
    assert_eq!(solved.unique, Some(true));
    let certificate = solved.certificate.expect("forbidden diagonal");
    assert!(certificate.certifies(&costs, 3, 3, &solved.rows, &solved.columns));

    let mut attack = costs.clone();
    attack[1] = 40.0;
    attack[2] = -1.0e-6;
    attack[3] = -1.0e-6;
    attack[7] = -1.0e-6;
    attack[5] = f64::INFINITY;
    assert!(!certificate.certifies(&attack, 3, 3, &solved.rows, &solved.columns));
}

#[test]
fn a_certificate_fuzz_matches_a_fresh_solve() {
    let mut counts = FuzzCounts::default();
    for case in fuzz_cases() {
        probe_case(&case, &mut counts);
    }
    assert_eq!(
        counts.unsound,
        0,
        "unsound {} accepted {} rejected {} cheaper {} tried {} transposed {}",
        counts.unsound,
        counts.accepted,
        counts.rejected,
        counts.cheaper,
        counts.tried,
        counts.transposed
    );
    assert!(counts.tried >= 400, "tried {}", counts.tried);
    assert!(
        counts.accepted >= 120 && counts.accepted * 5 >= counts.tried,
        "accepted {} tried {}",
        counts.accepted,
        counts.tried
    );
    assert!(
        counts.rejected >= 200 && counts.rejected * 5 >= counts.tried,
        "rejected {} tried {}",
        counts.rejected,
        counts.tried
    );
    assert!(counts.cheaper >= 40, "cheaper {}", counts.cheaper);
    assert!(counts.transposed >= 40, "transposed {}", counts.transposed);
    assert!(counts.brute_checks >= 40, "brute {}", counts.brute_checks);
    assert!(counts.fresh_only, "large shapes");
    assert!(counts.square && counts.wide && counts.tall, "shapes");
    assert!(counts.nonzero_duals, "duals");
    assert!(
        counts.plain
            && counts.negative
            && counts.offset
            && counts.maximize
            && counts.forbid
            && counts.small
            && counts.scaled,
        "modes"
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FuzzMode {
    Plain,
    Negative,
    Offset,
    Maximize,
    Forbid,
    Small,
    Scaled,
}

struct FuzzCase {
    rows: usize,
    cols: usize,
    mode: FuzzMode,
    exhaustive: bool,
    salt: u64,
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Default)]
struct FuzzCounts {
    tried: u32,
    accepted: u32,
    rejected: u32,
    cheaper: u32,
    unsound: u32,
    transposed: u32,
    brute_checks: u32,
    square: bool,
    wide: bool,
    tall: bool,
    plain: bool,
    negative: bool,
    offset: bool,
    maximize: bool,
    forbid: bool,
    small: bool,
    scaled: bool,
    nonzero_duals: bool,
    fresh_only: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Cheap,
    Escape,
}

struct Move {
    row: usize,
    col: usize,
    role: Role,
}

struct Family {
    moves: Vec<Move>,
    alt_rows: Vec<usize>,
    alt_cols: Vec<usize>,
}

struct Layout<'a> {
    base: &'a [f64],
    rows: usize,
    cols: usize,
    objective: Objective,
    row_duals: &'a [f64],
    col_duals: &'a [f64],
    held_rows: &'a [usize],
    held_cols: &'a [usize],
    family: &'a Family,
    certificate: &'a Certificate,
    config: &'a AssignmentConfig,
    exhaustive: bool,
    square: bool,
}

fn fuzz_cases() -> Vec<FuzzCase> {
    let mut cases = Vec::new();
    let small = [
        (2usize, 2usize),
        (3, 3),
        (4, 4),
        (3, 5),
        (5, 3),
        (4, 6),
        (6, 4),
    ];
    let modes = [
        FuzzMode::Plain,
        FuzzMode::Negative,
        FuzzMode::Offset,
        FuzzMode::Maximize,
        FuzzMode::Forbid,
        FuzzMode::Small,
    ];
    for (rows, cols) in small {
        for mode in modes {
            if mode == FuzzMode::Forbid && (rows < 3 || cols < 3) {
                continue;
            }
            cases.push(FuzzCase {
                rows,
                cols,
                mode,
                exhaustive: true,
                salt: fuzz_salt(rows, cols, mode),
            });
        }
    }
    let large = [(12usize, 12usize), (8, 13), (13, 8)];
    for (rows, cols) in large {
        for mode in [FuzzMode::Plain, FuzzMode::Negative, FuzzMode::Offset] {
            cases.push(FuzzCase {
                rows,
                cols,
                mode,
                exhaustive: false,
                salt: fuzz_salt(rows, cols, mode),
            });
        }
    }
    cases.push(FuzzCase {
        rows: 3,
        cols: 5,
        mode: FuzzMode::Scaled,
        exhaustive: true,
        salt: fuzz_salt(3, 5, FuzzMode::Scaled),
    });
    cases
}

fn fuzz_salt(rows: usize, cols: usize, mode: FuzzMode) -> u64 {
    let tag = match mode {
        FuzzMode::Plain => 1,
        FuzzMode::Negative => 2,
        FuzzMode::Offset => 3,
        FuzzMode::Maximize => 4,
        FuzzMode::Forbid => 5,
        FuzzMode::Small => 6,
        FuzzMode::Scaled => 7,
    };
    0x00C0_FFEE ^ ((rows as u64) << 24) ^ ((cols as u64) << 8) ^ tag
}

fn probe_case(case: &FuzzCase, counts: &mut FuzzCounts) {
    let (costs, objective, forbid) = fuzz_costs(case);
    let config = AssignmentConfig::default()
        .with_solver(Solver::ShortestPaths)
        .with_detail(Detail::Certificate)
        .with_objective(objective)
        .with_non_finite(if forbid {
            NonFinite::Forbid
        } else {
            NonFinite::Reject
        });
    let solved = solve_assignment(&costs, case.rows, case.cols, &config).expect("base solve");
    let certificate = solved.certificate.expect("certificate");
    assert_eq!(solved.solver, Solver::ShortestPaths, "solver");
    assert_eq!(solved.unique, Some(true), "unique");
    let matched = solved.rows.len();
    let want: Vec<usize> = (0..matched).collect();
    assert_eq!(solved.rows, want, "rows {} {}", case.rows, case.cols);
    assert_eq!(solved.columns, want, "columns {} {}", case.rows, case.cols);
    assert!(
        certificate.certifies(&costs, case.rows, case.cols, &solved.rows, &solved.columns),
        "base certificate"
    );
    if certificate
        .row_duals()
        .iter()
        .chain(certificate.column_duals())
        .any(|dual| *dual != 0.0)
    {
        counts.nonzero_duals = true;
    }
    let working = to_working(&costs, objective);
    let mut state = case.salt;
    let start = usize::try_from(lcg(&mut state) % matched as u64).unwrap_or(0);
    let before = counts.tried;
    let cycle = cycle_family(&solved.rows, &solved.columns, start);
    sweep_family(
        &Layout {
            base: &working,
            rows: case.rows,
            cols: case.cols,
            objective,
            row_duals: certificate.row_duals(),
            col_duals: certificate.column_duals(),
            held_rows: &solved.rows,
            held_cols: &solved.columns,
            family: &cycle,
            certificate: &certificate,
            config: &config,
            exhaustive: case.exhaustive,
            square: case.rows == case.cols,
        },
        counts,
    );
    if let Some(path) = path_family(case.rows, case.cols, &solved.rows, &solved.columns, start) {
        sweep_family(
            &Layout {
                base: &working,
                rows: case.rows,
                cols: case.cols,
                objective,
                row_duals: certificate.row_duals(),
                col_duals: certificate.column_duals(),
                held_rows: &solved.rows,
                held_cols: &solved.columns,
                family: &path,
                certificate: &certificate,
                config: &config,
                exhaustive: case.exhaustive,
                square: case.rows == case.cols,
            },
            counts,
        );
    }
    if counts.tried > before {
        note_case(case, counts);
    }
}

fn note_case(case: &FuzzCase, counts: &mut FuzzCounts) {
    match case.mode {
        FuzzMode::Plain => counts.plain = true,
        FuzzMode::Negative => counts.negative = true,
        FuzzMode::Offset => counts.offset = true,
        FuzzMode::Maximize => counts.maximize = true,
        FuzzMode::Forbid => counts.forbid = true,
        FuzzMode::Small => counts.small = true,
        FuzzMode::Scaled => counts.scaled = true,
    }
    if case.rows == case.cols {
        counts.square = true;
    } else if case.rows < case.cols {
        counts.wide = true;
    } else {
        counts.tall = true;
    }
    if !case.exhaustive {
        counts.fresh_only = true;
    }
}

fn fuzz_costs(case: &FuzzCase) -> (Vec<f64>, Objective, bool) {
    let (objective, negative, offset, scale, forbid, scaled) = match case.mode {
        FuzzMode::Plain => (Objective::Minimize, false, 0.0, 1.0, false, false),
        FuzzMode::Negative => (Objective::Minimize, true, 0.0, 1.0, false, false),
        FuzzMode::Offset => (Objective::Minimize, false, 2f64.powi(40), 1.0, false, false),
        FuzzMode::Maximize => (Objective::Maximize, false, 0.0, 1.0, false, false),
        FuzzMode::Forbid => (Objective::Minimize, false, 0.0, 1.0, true, false),
        FuzzMode::Small => (Objective::Minimize, false, 0.0, 1.0e-4, false, false),
        FuzzMode::Scaled => (
            Objective::Minimize,
            false,
            0.0,
            2f64.powi(1020),
            false,
            true,
        ),
    };
    let peak = offset.abs().max(scale);
    let slack_floor = 1.0e-8 * (1.0 + peak.max(1.0));
    let gap = if scaled {
        scale
    } else {
        (1.0e-4 * scale).max(100.0 * slack_floor)
    };
    let mut state = case.salt;
    let mut costs = vec![0.0; case.rows * case.cols];
    let matched = case.rows.min(case.cols);
    for row in 0..case.rows {
        for col in 0..case.cols {
            let unit = (lcg(&mut state) % 10_000) as f64 / 10_000.0;
            let preferred = row < matched && col == row;
            let value = if scaled {
                let wobble = (unit - 0.5) * 0.01 * gap;
                if preferred {
                    gap * 0.001 + wobble * 0.001
                } else {
                    gap + wobble
                }
            } else {
                let wobble = (unit - 0.5) * 0.1 * gap;
                let base = if objective == Objective::Maximize {
                    if preferred { gap } else { 0.0 }
                } else if negative {
                    if preferred { -gap } else { 0.0 }
                } else if preferred {
                    0.0
                } else {
                    gap
                };
                base + wobble + offset
            };
            costs[row * case.cols + col] = value;
        }
    }
    if forbid {
        costs[case.cols - 1] = f64::INFINITY;
    }
    (costs, objective, forbid)
}

fn to_working(costs: &[f64], objective: Objective) -> Vec<f64> {
    match objective {
        Objective::Minimize => costs.to_vec(),
        Objective::Maximize => costs.iter().map(|value| -value).collect(),
    }
}

fn cycle_family(held_rows: &[usize], held_cols: &[usize], start: usize) -> Family {
    let k = held_rows.len();
    let span = if k >= 3 { 3 } else { 2 };
    let mut alt_cols = held_cols.to_vec();
    let mut moves = Vec::with_capacity(span);
    for step in 0..span {
        let from = (start + step) % k;
        let to = if step + 1 == span {
            start % k
        } else {
            (start + step + 1) % k
        };
        let role = if step + 1 == span {
            Role::Escape
        } else {
            Role::Cheap
        };
        moves.push(Move {
            row: held_rows[from],
            col: held_cols[to],
            role,
        });
        alt_cols[from] = held_cols[to];
    }
    Family {
        moves,
        alt_rows: held_rows.to_vec(),
        alt_cols,
    }
}

fn path_family(
    rows: usize,
    cols: usize,
    held_rows: &[usize],
    held_cols: &[usize],
    start: usize,
) -> Option<Family> {
    if rows < cols {
        wide_family(held_rows, held_cols, start, cols)
    } else if rows > cols {
        tall_family(rows, held_rows, held_cols, start)
    } else {
        None
    }
}

fn wide_family(
    held_rows: &[usize],
    held_cols: &[usize],
    start: usize,
    cols: usize,
) -> Option<Family> {
    let k = held_rows.len();
    let free = (0..cols).find(|col| !held_cols.contains(col))?;
    let span = if k >= 3 { 3 } else { 2 };
    let mut alt_cols = held_cols.to_vec();
    let mut moves = Vec::with_capacity(span);
    for step in 0..span - 1 {
        let from = (start + step) % k;
        let to = (start + step + 1) % k;
        moves.push(Move {
            row: held_rows[from],
            col: held_cols[to],
            role: Role::Cheap,
        });
        alt_cols[from] = held_cols[to];
    }
    let last = (start + span - 1) % k;
    moves.push(Move {
        row: held_rows[last],
        col: free,
        role: Role::Escape,
    });
    alt_cols[last] = free;
    Some(Family {
        moves,
        alt_rows: held_rows.to_vec(),
        alt_cols,
    })
}

fn tall_family(
    rows: usize,
    held_rows: &[usize],
    held_cols: &[usize],
    start: usize,
) -> Option<Family> {
    let k = held_rows.len();
    let free = (0..rows).find(|row| !held_rows.contains(row))?;
    let span = if k >= 3 { 3 } else { 2 };
    let mut alt_rows = held_rows.to_vec();
    let mut alt_cols = held_cols.to_vec();
    let mut moves = Vec::with_capacity(span);
    for step in 0..span - 1 {
        let from = (start + step) % k;
        let to = (start + step + 1) % k;
        moves.push(Move {
            row: held_rows[from],
            col: held_cols[to],
            role: Role::Cheap,
        });
        alt_cols[from] = held_cols[to];
    }
    let last = (start + span - 1) % k;
    moves.push(Move {
        row: free,
        col: held_cols[start % k],
        role: Role::Escape,
    });
    alt_rows[last] = free;
    alt_cols[last] = held_cols[start % k];
    Some(Family {
        moves,
        alt_rows,
        alt_cols,
    })
}

fn sweep_family(layout: &Layout<'_>, counts: &mut FuzzCounts) {
    let slack = noise_slack_of(layout.base);
    if !(slack.is_finite() && slack > 0.0) {
        return;
    }
    let mut factors = vec![0.5_f64, 1.5];
    let center = family_center(layout, slack);
    if let Some(bound) = boundary_factor(layout, center) {
        for step in [-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0] {
            factors.push(bound + step);
        }
    } else {
        for step in [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0] {
            factors.push(center + step);
        }
    }
    for factor in factors {
        if !factor.is_finite() {
            continue;
        }
        let Some(costs) = plant(layout, factor) else {
            continue;
        };
        score_plant(layout, counts, &costs, false);
        if layout.square {
            let flipped = transpose_costs(&costs, layout.rows, layout.cols);
            score_plant(layout, counts, &flipped, true);
        }
    }
}

fn family_center(layout: &Layout<'_>, slack: f64) -> f64 {
    let matched = layout.held_rows.len() as f64;
    let path =
        layout.family.moves.iter().any(|step| {
            !layout.held_rows.contains(&step.row) || !layout.held_cols.contains(&step.col)
        });
    let extra = if path && slack > 0.0 {
        let penalty = if layout.rows <= layout.cols {
            dual_span(layout.col_duals, layout.held_cols)
        } else {
            dual_span(layout.row_duals, layout.held_rows)
        };
        (penalty / slack).max(0.0)
    } else {
        0.0
    };
    2.0 * matched + extra
}

fn dual_span(duals: &[f64], matched: &[usize]) -> f64 {
    let mut max_matched = f64::NEG_INFINITY;
    let mut min_free = f64::INFINITY;
    for (index, &dual) in duals.iter().enumerate() {
        if !dual.is_finite() {
            return 0.0;
        }
        if matched.contains(&index) {
            max_matched = max_matched.max(dual);
        } else {
            min_free = min_free.min(dual);
        }
    }
    if max_matched.is_finite() && min_free.is_finite() {
        (max_matched - min_free).max(0.0)
    } else {
        0.0
    }
}

fn boundary_factor(layout: &Layout<'_>, center: f64) -> Option<f64> {
    let mut lo = (center - 48.0).max(0.0);
    let mut hi = center + 48.0;
    let mut lo_hit = accepts(layout, lo)?;
    let mut hi_hit = accepts(layout, hi)?;
    for _ in 0..4 {
        if !lo_hit || hi_hit {
            break;
        }
        lo = hi;
        lo_hit = hi_hit;
        hi += 64.0 + center.abs();
        hi_hit = accepts(layout, hi)?;
    }
    for _ in 0..4 {
        if lo_hit || !hi_hit {
            break;
        }
        hi = lo;
        hi_hit = lo_hit;
        lo = (lo - 32.0).max(0.0);
        lo_hit = accepts(layout, lo)?;
    }
    if lo_hit || !hi_hit {
        return None;
    }
    let mut steps = 12i32;
    let span = hi - lo;
    while span / 2f64.powi(steps) > 0.25 && steps < 28 {
        steps += 1;
    }
    for _ in 0..steps {
        let mid = 0.5 * (lo + hi);
        if accepts(layout, mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

fn accepts(layout: &Layout<'_>, factor: f64) -> Option<bool> {
    let costs = plant(layout, factor)?;
    let rows = costs.len() / layout.cols;
    Some(layout.certificate.certifies(
        &costs,
        rows,
        layout.cols,
        layout.held_rows,
        layout.held_cols,
    ))
}

fn plant(layout: &Layout<'_>, factor: f64) -> Option<Vec<f64>> {
    let mut working = layout.base.to_vec();
    let mut slack = noise_slack_of(&working);
    for _ in 0..4 {
        for step in &layout.family.moves {
            let target = match step.role {
                Role::Escape => factor * slack,
                Role::Cheap => -slack,
            };
            if !place_edge(
                &mut working,
                layout.cols,
                step.row,
                step.col,
                layout.row_duals[step.row],
                layout.col_duals[step.col],
                target,
                slack,
            ) {
                return None;
            }
        }
        lift_other_free(layout, &mut working, slack);
        let fitted = noise_slack_of(&working);
        if (fitted - slack).abs() <= slack * 1.0e-9 + f64::MIN_POSITIVE {
            return Some(to_input(&working, layout.objective));
        }
        slack = fitted;
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn place_edge(
    working: &mut [f64],
    cols: usize,
    row: usize,
    column: usize,
    row_dual: f64,
    col_dual: f64,
    target: f64,
    slack: f64,
) -> bool {
    let index = row * cols + column;
    if !working[index].is_finite()
        || !row_dual.is_finite()
        || !col_dual.is_finite()
        || !target.is_finite()
    {
        return false;
    }
    working[index] = row_dual + col_dual + target;
    if !working[index].is_finite() {
        return false;
    }
    for _ in 0..32 {
        let reduced = working[index] - row_dual - col_dual;
        if reduced >= target {
            break;
        }
        let next = working[index].next_up();
        if next == working[index] || !next.is_finite() {
            break;
        }
        working[index] = next;
    }
    let reduced = working[index] - row_dual - col_dual;
    reduced.is_finite() && (reduced - target).abs() <= 0.05 * slack.abs()
}

fn lift_other_free(layout: &Layout<'_>, working: &mut [f64], slack: f64) {
    let penalty = if layout.rows <= layout.cols {
        dual_span(layout.col_duals, layout.held_cols)
    } else {
        dual_span(layout.row_duals, layout.held_rows)
    };
    let matched = layout.held_rows.len() as f64;
    let target = penalty + (4.0 * matched + 32.0) * slack;
    if !target.is_finite() {
        return;
    }
    for row in 0..layout.rows {
        for col in 0..layout.cols {
            if layout
                .held_rows
                .iter()
                .zip(layout.held_cols)
                .any(|(&held_row, &held_col)| held_row == row && held_col == col)
            {
                continue;
            }
            if layout
                .family
                .moves
                .iter()
                .any(|step| step.row == row && step.col == col)
            {
                continue;
            }
            let free = if layout.rows <= layout.cols {
                !layout.held_cols.contains(&col)
            } else {
                !layout.held_rows.contains(&row)
            };
            if !free {
                continue;
            }
            let index = row * layout.cols + col;
            if !working[index].is_finite() {
                continue;
            }
            let reduced = working[index] - layout.row_duals[row] - layout.col_duals[col];
            if reduced > target {
                continue;
            }
            let lifted = layout.row_duals[row] + layout.col_duals[col] + target;
            if lifted.is_finite() {
                working[index] = lifted;
            }
        }
    }
}

fn score_plant(layout: &Layout<'_>, counts: &mut FuzzCounts, costs: &[f64], transposed: bool) {
    let (rows, cols, held_rows, held_cols, certificate) = if transposed {
        let (rows_t, cols_t) = ordered_inverse(layout.held_rows, layout.held_cols);
        return score_transposed(layout, counts, costs, &rows_t, &cols_t);
    } else {
        (
            layout.rows,
            layout.cols,
            layout.held_rows,
            layout.held_cols,
            layout.certificate,
        )
    };
    judge(
        counts,
        layout,
        costs,
        rows,
        cols,
        held_rows,
        held_cols,
        &layout.family.alt_rows,
        &layout.family.alt_cols,
        certificate,
        false,
    );
}

fn score_transposed(
    layout: &Layout<'_>,
    counts: &mut FuzzCounts,
    costs: &[f64],
    held_rows: &[usize],
    held_cols: &[usize],
) {
    let (alt_rows, alt_cols) = ordered_inverse(&layout.family.alt_rows, &layout.family.alt_cols);
    let certificate = layout.certificate.transposed();
    judge(
        counts,
        layout,
        costs,
        layout.cols,
        layout.rows,
        held_rows,
        held_cols,
        &alt_rows,
        &alt_cols,
        &certificate,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn judge(
    counts: &mut FuzzCounts,
    layout: &Layout<'_>,
    costs: &[f64],
    rows: usize,
    cols: usize,
    held_rows: &[usize],
    held_cols: &[usize],
    alt_rows: &[usize],
    alt_cols: &[usize],
    certificate: &Certificate,
    transposed: bool,
) {
    assert!(
        perfect_matching(held_rows, held_cols, rows, cols),
        "held matching"
    );
    assert!(
        perfect_matching(alt_rows, alt_cols, rows, cols),
        "alt matching"
    );
    let held = pair_cost(costs, cols, held_rows, held_cols);
    let alt = pair_cost(costs, cols, alt_rows, alt_cols);
    let tol = fuzz_tol(costs, held_rows.len());
    let alt_better = objective_gap(layout.objective, held, alt) > tol;
    counts.tried += 1;
    if transposed {
        counts.transposed += 1;
    }
    if alt_better {
        counts.cheaper += 1;
    }
    if !certificate.certifies(costs, rows, cols, held_rows, held_cols) {
        counts.rejected += 1;
        return;
    }
    counts.accepted += 1;
    let mut bad = alt_better;
    match solve_assignment(costs, rows, cols, layout.config) {
        Ok(fresh) => bad |= objective_gap(layout.objective, held, fresh.total) > tol,
        Err(_) => bad = true,
    }
    if layout.exhaustive {
        counts.brute_checks += 1;
        let allowed: Vec<u8> = costs
            .iter()
            .map(|cost| u8::from(cost.is_finite()))
            .collect();
        match brute(costs, rows, cols, layout.objective, &allowed) {
            Some(best) => bad |= objective_gap(layout.objective, held, best) > tol,
            None => bad = true,
        }
    }
    if bad {
        counts.unsound += 1;
    }
}

fn perfect_matching(rows: &[usize], cols: &[usize], n_rows: usize, n_cols: usize) -> bool {
    if rows.len() != cols.len() || rows.len() != n_rows.min(n_cols) {
        return false;
    }
    let mut seen_rows = vec![false; n_rows];
    let mut seen_cols = vec![false; n_cols];
    for (&row, &col) in rows.iter().zip(cols) {
        if row >= n_rows || col >= n_cols || seen_rows[row] || seen_cols[col] {
            return false;
        }
        seen_rows[row] = true;
        seen_cols[col] = true;
    }
    true
}

fn fuzz_tol(costs: &[f64], pairs: usize) -> f64 {
    let scale = max_abs(costs).max(1.0);
    pairs as f64 * 64.0 * f64::EPSILON * scale
}
fn max_abs(costs: &[f64]) -> f64 {
    let mut scale = 1.0_f64;
    for value in costs {
        if value.is_finite() {
            scale = scale.max(value.abs());
        }
    }
    scale
}

fn noise_slack_of(costs: &[f64]) -> f64 {
    1.0e-8 * (1.0 + max_abs(costs))
}

fn to_input(working: &[f64], objective: Objective) -> Vec<f64> {
    match objective {
        Objective::Minimize => working.to_vec(),
        Objective::Maximize => working.iter().copied().map(|value| -value).collect(),
    }
}

fn working_base(
    rows: usize,
    cols: usize,
    matched_rows: &[usize],
    matched_cols: &[usize],
    row_duals: &[f64],
    col_duals: &[f64],
) -> Vec<f64> {
    let mut peak = 0.0_f64;
    for dual in row_duals.iter().chain(col_duals.iter()) {
        peak = peak.max(dual.abs());
    }
    let filler = 40.0_f64.max(4.0 * peak + 40.0);
    let mut working = vec![filler; rows * cols];
    for (&row, &column) in matched_rows.iter().zip(matched_cols.iter()) {
        write_reduced(
            &mut working,
            cols,
            row,
            column,
            row_duals[row],
            col_duals[column],
            0.0,
        );
    }
    working
}

fn lock_edges(
    working: &mut [f64],
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    edges: &[(usize, usize, f64)],
) -> Option<f64> {
    let mut slack = noise_slack_of(working);
    for _fit in 0..2 {
        for &(row, column, sign) in edges {
            write_reduced(
                working,
                cols,
                row,
                column,
                row_duals[row],
                col_duals[column],
                sign * slack,
            );
        }
        let fitted = noise_slack_of(working);
        if fitted == slack {
            return Some(slack);
        }
        slack = fitted;
    }
    None
}

fn edge_holds(reduced: f64, slack: f64, escape: bool) -> bool {
    if escape {
        reduced > slack
    } else {
        reduced >= -slack && reduced <= slack
    }
}

fn settle_edges(
    working: &mut [f64],
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    edges: &[(usize, usize, f64)],
    slack: f64,
) -> bool {
    for &(row, column, sign) in edges {
        let index = row * cols + column;
        let escape = sign > 0.0;
        for _ in 0..16 {
            let reduced = working[index] - row_duals[row] - col_duals[column];
            if edge_holds(reduced, slack, escape) {
                break;
            }
            working[index] = working[index].next_up();
        }
        let reduced = working[index] - row_duals[row] - col_duals[column];
        if !edge_holds(reduced, slack, escape) {
            return false;
        }
    }
    noise_slack_of(working) == slack
}

fn objective_gap(objective: Objective, stored: f64, alt: f64) -> f64 {
    match objective {
        Objective::Minimize => stored - alt,
        Objective::Maximize => alt - stored,
    }
}

fn shaped_base(
    rows: usize,
    cols: usize,
    mag: f64,
    negative: bool,
    offset: f64,
    objective: Objective,
) -> Vec<f64> {
    let scale = offset.abs().max(40.0 * mag).max(1.0);
    let gap = (40.0 * mag).max(1.0e-6 * (1.0 + scale));
    let (diag, off) = if objective == Objective::Maximize {
        (offset + gap, offset)
    } else if negative {
        (offset - gap, offset)
    } else {
        (offset, offset + gap)
    };
    let mut costs = vec![off; rows * cols];
    let matched = rows.min(cols);
    for index in 0..matched {
        costs[index * cols + index] = diag;
    }
    costs
}

struct Planted {
    costs: Vec<f64>,
    stored: f64,
    alt: f64,
    slack: f64,
    rows: Vec<usize>,
    columns: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn plant_edges(
    rows: usize,
    cols: usize,
    matched_rows: &[usize],
    matched_cols: &[usize],
    row_duals: &[f64],
    col_duals: &[f64],
    objective: Objective,
    edges: &[(usize, usize, f64)],
    alt_rows: Vec<usize>,
    alt_cols: Vec<usize>,
) -> Option<Planted> {
    let mut working = working_base(rows, cols, matched_rows, matched_cols, row_duals, col_duals);
    let slack = lock_edges(&mut working, cols, row_duals, col_duals, edges)?;
    if !settle_edges(&mut working, cols, row_duals, col_duals, edges, slack) {
        return None;
    }
    let costs = to_input(&working, objective);
    let stored = pair_cost(&costs, cols, matched_rows, matched_cols);
    let alt = pair_cost(&costs, cols, &alt_rows, &alt_cols);
    if objective_gap(objective, stored, alt) <= slack * 0.25 {
        return None;
    }
    Some(Planted {
        costs,
        stored,
        alt,
        slack,
        rows: alt_rows,
        columns: alt_cols,
    })
}

#[allow(clippy::too_many_arguments)]
fn cycle_plant(
    rows: usize,
    cols: usize,
    matched_rows: &[usize],
    matched_cols: &[usize],
    row_duals: &[f64],
    col_duals: &[f64],
    objective: Objective,
    start: usize,
) -> Option<Planted> {
    let width = matched_rows.len();
    if width < 3 {
        return None;
    }
    let i0 = start % width;
    let i1 = (start + 1) % width;
    let i2 = (start + 2) % width;
    let r0 = matched_rows[i0];
    let r1 = matched_rows[i1];
    let r2 = matched_rows[i2];
    let c0 = matched_cols[i0];
    let c1 = matched_cols[i1];
    let c2 = matched_cols[i2];
    if c0 == c1 || c1 == c2 || c0 == c2 {
        return None;
    }
    let mut alt_cols = matched_cols.to_vec();
    alt_cols[i0] = c1;
    alt_cols[i1] = c2;
    alt_cols[i2] = c0;
    plant_edges(
        rows,
        cols,
        matched_rows,
        matched_cols,
        row_duals,
        col_duals,
        objective,
        &[(r0, c1, 1.5), (r1, c2, -1.0), (r2, c0, -1.0)],
        matched_rows.to_vec(),
        alt_cols,
    )
}

#[allow(clippy::too_many_arguments)]
fn wide_path_plant(
    rows: usize,
    cols: usize,
    matched_rows: &[usize],
    matched_cols: &[usize],
    row_duals: &[f64],
    col_duals: &[f64],
    objective: Objective,
    start: usize,
    free: usize,
) -> Option<Planted> {
    let width = matched_rows.len();
    if rows > cols || width < 3 {
        return None;
    }
    let i0 = start % width;
    let i1 = (start + 1) % width;
    let i2 = (start + 2) % width;
    let r0 = matched_rows[i0];
    let r1 = matched_rows[i1];
    let r2 = matched_rows[i2];
    let c1 = matched_cols[i1];
    let c2 = matched_cols[i2];
    let mut alt_cols = matched_cols.to_vec();
    alt_cols[i0] = c1;
    alt_cols[i1] = c2;
    alt_cols[i2] = free;
    plant_edges(
        rows,
        cols,
        matched_rows,
        matched_cols,
        row_duals,
        col_duals,
        objective,
        &[(r0, c1, -1.0), (r1, c2, -1.0), (r2, free, 1.5)],
        matched_rows.to_vec(),
        alt_cols,
    )
}

#[allow(clippy::too_many_arguments)]
fn tall_path_plant(
    rows: usize,
    cols: usize,
    matched_rows: &[usize],
    matched_cols: &[usize],
    row_duals: &[f64],
    col_duals: &[f64],
    objective: Objective,
    start: usize,
    free: usize,
) -> Option<Planted> {
    let width = matched_rows.len();
    if rows <= cols || width < 3 {
        return None;
    }
    let i0 = start % width;
    let i1 = (start + 1) % width;
    let i2 = (start + 2) % width;
    let r0 = matched_rows[i0];
    let r1 = matched_rows[i1];
    let _r2 = matched_rows[i2];
    let c0 = matched_cols[i0];
    let c1 = matched_cols[i1];
    let c2 = matched_cols[i2];
    let mut alt_rows = matched_rows.to_vec();
    let mut alt_cols = matched_cols.to_vec();
    alt_rows[i0] = free;
    alt_cols[i0] = c0;
    alt_rows[i1] = r0;
    alt_cols[i1] = c1;
    alt_rows[i2] = r1;
    alt_cols[i2] = c2;
    plant_edges(
        rows,
        cols,
        matched_rows,
        matched_cols,
        row_duals,
        col_duals,
        objective,
        &[(free, c0, 1.5), (r0, c1, -1.0), (r1, c2, -1.0)],
        alt_rows,
        alt_cols,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_planted(
    planted: &Planted,
    rows: usize,
    cols: usize,
    objective: Objective,
    config: &AssignmentConfig,
    certificate: &Certificate,
    matched_rows: &[usize],
    matched_cols: &[usize],
    allowed: &[u8],
) {
    assert!(
        !certificate.certifies(
            planted.costs.as_slice(),
            rows,
            cols,
            matched_rows,
            matched_cols
        ),
        "certificate accepted a cheaper matching"
    );
    let fresh = solve_assignment(&planted.costs, rows, cols, config).unwrap();
    let best = brute(&planted.costs, rows, cols, objective, allowed).unwrap();
    let fresh_gap = objective_gap(objective, planted.stored, fresh.total);
    let best_gap = objective_gap(objective, planted.stored, best);
    let alt_gap = objective_gap(objective, planted.stored, planted.alt);
    assert!(
        fresh_gap > 0.0 && best_gap > 0.0 && alt_gap > planted.slack * 0.25,
        "stored {} fresh {} best {best} alt {} slack {}",
        planted.stored,
        fresh.total,
        planted.alt,
        planted.slack
    );
}

#[test]
fn a_stored_dual_attack_is_cheaper_than_the_certificate() {
    let shapes = [
        (3usize, 3usize),
        (4, 4),
        (5, 5),
        (6, 6),
        (3, 4),
        (3, 5),
        (4, 6),
        (5, 3),
        (6, 4),
        (6, 3),
    ];
    let modes = [
        (1.0_f64, false, 0.0, Objective::Minimize, false),
        (1.0, true, 0.0, Objective::Minimize, false),
        (1024.0, false, 0.0, Objective::Minimize, false),
        (1.0, false, 2.0f64.powi(40), Objective::Minimize, false),
        (1.0, false, 0.0, Objective::Maximize, false),
        (1.0, false, 0.0, Objective::Minimize, true),
    ];
    let mut cycles = 0usize;
    let mut paths = 0usize;
    let mut transposed = 0usize;
    let mut forbidden = 0usize;
    for &(rows, cols) in &shapes {
        for &(mag, negative, offset, objective, forbid) in &modes {
            let mut base = shaped_base(rows, cols, mag, negative, offset, objective);
            let mut config = AssignmentConfig::default()
                .with_solver(Solver::ShortestPaths)
                .with_detail(Detail::Certificate)
                .with_objective(objective);
            if forbid {
                base[1] = f64::INFINITY;
                config = config.with_non_finite(NonFinite::Forbid);
            }
            let solved = solve_assignment(&base, rows, cols, &config).expect("base");
            let certificate = match solved.certificate {
                Some(certificate) => certificate,
                None => panic!(
                    "no certificate {rows}x{cols} mag {mag} neg {negative} offset {offset} obj {objective:?} forbid {forbid} unique {:?} columns {:?}",
                    solved.unique, solved.columns
                ),
            };
            assert_eq!(solved.unique, Some(true));
            assert!(certificate.certifies(&base, rows, cols, &solved.rows, &solved.columns));
            let row_duals = certificate.row_duals();
            let col_duals = certificate.column_duals();
            let width = solved.rows.len();
            for start in 0..width {
                let Some(mut planted) = cycle_plant(
                    rows,
                    cols,
                    &solved.rows,
                    &solved.columns,
                    row_duals,
                    col_duals,
                    objective,
                    start,
                ) else {
                    continue;
                };
                let mut allowed = vec![1u8; rows * cols];
                if forbid {
                    let mut blocked = vec![false; rows * cols];
                    for (&row, &column) in solved.rows.iter().zip(solved.columns.iter()) {
                        blocked[row * cols + column] = true;
                    }
                    for (&row, &column) in planted.rows.iter().zip(planted.columns.iter()) {
                        blocked[row * cols + column] = true;
                    }
                    let Some(slot) = blocked.iter().position(|&flag| !flag) else {
                        continue;
                    };
                    planted.costs[slot] = f64::INFINITY;
                    allowed[slot] = 0;
                }
                check_planted(
                    &planted,
                    rows,
                    cols,
                    objective,
                    &config,
                    &certificate,
                    &solved.rows,
                    &solved.columns,
                    &allowed,
                );
                cycles += 1;
                if forbid {
                    forbidden += 1;
                }
                if rows == cols && objective == Objective::Minimize && !forbid {
                    let flipped = transpose_costs(&planted.costs, rows, cols);
                    let (inv_rows, inv_cols) = ordered_inverse(&solved.rows, &solved.columns);
                    assert!(
                        !certificate
                            .transposed()
                            .certifies(&flipped, rows, cols, &inv_rows, &inv_cols)
                    );
                    transposed += 1;
                }
            }
            let mut paths_here = 0usize;
            if rows <= cols {
                let mut used = vec![false; cols];
                for &column in &solved.columns {
                    used[column] = true;
                }
                for (free, &taken) in used.iter().enumerate() {
                    if taken || paths_here >= 3 {
                        continue;
                    }
                    for start in 0..width {
                        if paths_here >= 3 {
                            break;
                        }
                        let Some(planted) = wide_path_plant(
                            rows,
                            cols,
                            &solved.rows,
                            &solved.columns,
                            row_duals,
                            col_duals,
                            objective,
                            start,
                            free,
                        ) else {
                            continue;
                        };
                        let allowed = vec![1u8; rows * cols];
                        check_planted(
                            &planted,
                            rows,
                            cols,
                            objective,
                            &config,
                            &certificate,
                            &solved.rows,
                            &solved.columns,
                            &allowed,
                        );
                        paths += 1;
                        paths_here += 1;
                    }
                }
            } else {
                let mut used = vec![false; rows];
                for &row in &solved.rows {
                    used[row] = true;
                }
                for (free, &taken) in used.iter().enumerate() {
                    if taken || paths_here >= 3 {
                        continue;
                    }
                    for start in 0..width {
                        if paths_here >= 3 {
                            break;
                        }
                        let Some(planted) = tall_path_plant(
                            rows,
                            cols,
                            &solved.rows,
                            &solved.columns,
                            row_duals,
                            col_duals,
                            objective,
                            start,
                            free,
                        ) else {
                            continue;
                        };
                        let allowed = vec![1u8; rows * cols];
                        check_planted(
                            &planted,
                            rows,
                            cols,
                            objective,
                            &config,
                            &certificate,
                            &solved.rows,
                            &solved.columns,
                            &allowed,
                        );
                        paths += 1;
                        paths_here += 1;
                    }
                }
            }
        }
    }
    assert!(cycles >= 80, "cycles {cycles}");
    assert!(paths >= 24, "paths {paths}");
    assert!(transposed >= 16, "transposed {transposed}");
    assert!(forbidden >= 8, "forbidden {forbidden}");
}

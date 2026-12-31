// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Rectangular assignment.

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use rgsafemath_algo::assignment::{
    self, AssignmentConfig, AssignmentError, Detail, Guard, NonFinite, Objective, Solver, Stall,
};

use crate::arguments::{choice, count, value_error};
use crate::arrays::{reals, run};

/// One matching and the extra facts that the caller asked for.
#[derive(IntoPyObject)]
pub(crate) struct AssignmentReport {
    rows: Vec<usize>,
    columns: Vec<usize>,
    total: f64,
    unique: Option<bool>,
    solver: &'static str,
    row_duals: Option<Vec<f64>>,
    column_duals: Option<Vec<f64>>,
}

/// Matching of the rows of ``costs`` to distinct columns.
///
/// ``costs`` is a matrix. The result is a dictionary. ``rows`` and ``columns`` are the matched
/// pairs, with the rows in ascending order. ``total`` is the sum of the matched entries, in the
/// sign of ``costs``. ``objective`` is ``minimize`` or ``maximize``. ``solver`` is ``crossover``,
/// ``kuhn_munkres``, or ``shortest_paths``. Crossover uses Kuhn-Munkres below ``crossover_from``
/// and shortest paths from that square order on. ``detail`` is ``matching``, ``uniqueness``, or
/// ``certificate``. ``unique`` is then ``None``, or whether the optimum is the only one.
/// ``row_duals`` and ``column_duals`` are lists when a certificate exists, and ``None`` otherwise.
/// A true ``unique`` value can still leave both ``None``.
/// For a maximum, those duals are the duals of the negated costs.
/// ``non_finite`` is ``reject``, or ``forbid`` for ``+inf`` under minimize and ``-inf`` under
/// maximize. ``stall`` is ``refuse``, or ``fallback`` to shortest paths when Kuhn-Munkres gives up.
/// ``guard`` is ``repair`` or ``preserve``. Repair is the default. Preserve returns the unguarded
/// walk. The ``solver`` entry names the method that decided the pairs.
///
/// >>> rgsafemath.solve_assignment([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])["columns"]
/// [1, 0, 2]
#[pyfunction]
#[pyo3(signature = (
    costs,
    *,
    objective="minimize",
    solver="crossover",
    crossover_from=98,
    detail="matching",
    non_finite="reject",
    stall="fallback",
    guard="repair",
))]
#[allow(clippy::too_many_arguments)]
pub fn solve_assignment<'py>(
    costs: &Bound<'py, PyAny>,
    objective: &str,
    solver: &str,
    crossover_from: i64,
    detail: &str,
    non_finite: &str,
    stall: &str,
    guard: &str,
) -> PyResult<AssignmentReport> {
    let objective = choice(
        objective,
        "objective",
        &[
            ("minimize", Objective::Minimize),
            ("maximize", Objective::Maximize),
        ],
    )?;
    let from = count(crossover_from, "crossover_from")?;
    let solver = choice(
        solver,
        "solver",
        &[
            ("crossover", Solver::Crossover { from }),
            ("kuhn_munkres", Solver::KuhnMunkres),
            ("shortest_paths", Solver::ShortestPaths),
        ],
    )?;
    let detail = choice(
        detail,
        "detail",
        &[
            ("matching", Detail::Matching),
            ("uniqueness", Detail::Uniqueness),
            ("certificate", Detail::Certificate),
        ],
    )?;
    let non_finite = choice(
        non_finite,
        "non_finite",
        &[("reject", NonFinite::Reject), ("forbid", NonFinite::Forbid)],
    )?;
    let stall = choice(
        stall,
        "stall",
        &[("refuse", Stall::Refuse), ("fallback", Stall::Fallback)],
    )?;
    let guard = choice(
        guard,
        "guard",
        &[("repair", Guard::Repair), ("preserve", Guard::Preserve)],
    )?;
    let config = AssignmentConfig {
        objective,
        solver,
        detail,
        non_finite,
        stall,
        guard,
    };
    let costs = reals(costs, "costs")?;
    let (rows, columns) = costs.matrix("costs")?;
    let values = &costs[..];
    let assignment = run(costs.py(), values.len(), || {
        assignment::solve_assignment(values, rows, columns, &config)
    })
    .map_err(failed)?;
    let (row_duals, column_duals) = match &assignment.certificate {
        Some(certificate) => (
            Some(certificate.row_duals().to_vec()),
            Some(certificate.column_duals().to_vec()),
        ),
        None => (None, None),
    };
    Ok(AssignmentReport {
        rows: assignment.rows,
        columns: assignment.columns,
        total: assignment.total,
        unique: assignment.unique,
        solver: solver_name(assignment.solver),
        row_duals,
        column_duals,
    })
}

fn solver_name(solver: Solver) -> &'static str {
    match solver {
        Solver::KuhnMunkres => "kuhn_munkres",
        Solver::ShortestPaths => "shortest_paths",
        Solver::Crossover { .. } => "crossover",
    }
}

fn failed(err: AssignmentError) -> PyErr {
    match err {
        AssignmentError::NonFinite { index } => {
            value_error(format!("costs has a NaN or an infinity at index {index}"))
        }
        AssignmentError::Overflow => PyOverflowError::new_err(err.to_string()),
        AssignmentError::Shape
        | AssignmentError::Unsupported
        | AssignmentError::Infeasible
        | AssignmentError::Stalled => value_error(err),
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! C ABI for rectangular assignment.
//!
//! Status codes are the general `RGSAFEMATH_*` codes. `RGSAFEMATH_ERR_SHAPE` is a buffer whose
//! length is not the product of the dimensions, or a product that overflows. `RGSAFEMATH_ERR_RANGE`
//! is the solver's own arithmetic leaving binary64. A matched sum that is not finite is
//! returned with the matching. A zeroed config is the default: `crossover_from` of 0 means 98,
//! `stall` of 0 falls back to shortest paths, and `guard` of 0 repairs. `RGSAFEMATH_ERR_PIVOT` means no matching
//! of the smaller side exists. `RGSAFEMATH_ERR_NOT_CONVERGED` means the Kuhn-Munkres walk gave up.
//! `RGSAFEMATH_ERR_INVALID_ARG` is a null pointer, an unknown enumerator, a non-finite entry, or
//! Kuhn-Munkres on a matrix it does not solve. A panic inside the solver becomes
//! `RGSAFEMATH_ERR_NOT_CONVERGED` and does not cross the boundary.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rgsafemath_algo::assignment::{
    AssignmentConfig, AssignmentError, Detail, Guard, NonFinite, Objective, Solver, Stall,
    solve_assignment,
};

use super::buffers::{
    elem_span, load, optional_span, separate, status, store, store_optional, view,
};
use super::{
    RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_NOT_CONVERGED, RGSAFEMATH_ERR_PIVOT,
    RGSAFEMATH_ERR_RANGE, RGSAFEMATH_ERR_SHAPE,
};

/// Objective, solver, detail, non-finite policy, stall policy, and guard.
/// A null pointer selects the defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RgsafemathAssignmentConfig {
    /// `0` minimizes, `1` maximizes.
    pub objective: i32,
    /// `0` is crossover, `1` is Kuhn-Munkres, `2` is shortest paths.
    pub solver: i32,
    /// Square order at which crossover switches. Ignored for the other solvers.
    pub crossover_from: u32,
    /// `0` is the matching, `1` adds uniqueness, `2` adds a certificate.
    pub detail: i32,
    /// `0` rejects every non-finite entry, `1` forbids one infinity.
    pub non_finite: i32,
    /// `0` falls back to shortest paths, `1` returns when Kuhn-Munkres gives up.
    pub stall: i32,
    /// `0` repairs a coarse walk, `1` preserves it.
    pub guard: i32,
}

fn code(err: AssignmentError) -> i32 {
    match err {
        AssignmentError::Shape => RGSAFEMATH_ERR_SHAPE,
        AssignmentError::NonFinite { .. } | AssignmentError::Unsupported => {
            RGSAFEMATH_ERR_INVALID_ARG
        }
        AssignmentError::Overflow => RGSAFEMATH_ERR_RANGE,
        AssignmentError::Infeasible => RGSAFEMATH_ERR_PIVOT,
        AssignmentError::Stalled => RGSAFEMATH_ERR_NOT_CONVERGED,
    }
}

fn solver_code(solver: Solver) -> i32 {
    match solver {
        Solver::KuhnMunkres => 1,
        Solver::ShortestPaths | Solver::Crossover { .. } => 2,
    }
}

fn config_from(raw: RgsafemathAssignmentConfig) -> Result<AssignmentConfig, i32> {
    let objective = match raw.objective {
        0 => Objective::Minimize,
        1 => Objective::Maximize,
        _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
    };
    let solver = match raw.solver {
        0 => {
            let from = match raw.crossover_from {
                0 => rgsafemath_algo::assignment::SHORTEST_PATH_FROM,
                other => other as usize,
            };
            Solver::Crossover { from }
        }
        1 => Solver::KuhnMunkres,
        2 => Solver::ShortestPaths,
        _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
    };
    let detail = match raw.detail {
        0 => Detail::Matching,
        1 => Detail::Uniqueness,
        2 => Detail::Certificate,
        _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
    };
    let non_finite = match raw.non_finite {
        0 => NonFinite::Reject,
        1 => NonFinite::Forbid,
        _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
    };
    let stall = match raw.stall {
        0 => Stall::Fallback,
        1 => Stall::Refuse,
        _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
    };
    let guard = match raw.guard {
        0 => Guard::Repair,
        1 => Guard::Preserve,
        _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
    };
    Ok(AssignmentConfig {
        objective,
        solver,
        detail,
        non_finite,
        stall,
        guard,
    })
}

/// Matching of a row-major `rows` by `columns` cost matrix.
///
/// `matched_rows` and `matched_columns` each hold at least `min(rows, columns)` entries, which
/// `matched_cap` counts. `matched_count` and `total` receive the number of pairs and their sum.
/// `unique` receives `-1` when uniqueness was not requested, otherwise `0` or `1`. `solver_used`
/// receives `1` for Kuhn-Munkres and `2` for shortest paths. `row_duals` and `column_duals`, when
/// not null, receive one value per row and per column if a certificate exists. `has_certificate`
/// receives `1` or `0`. `non_finite_index` receives the row-major index of a refused entry.
/// A null `config` is the default. On error, only `non_finite_index` may be written.
///
/// # Safety
/// Each pointer is null or addresses the number of values given by its length. The output buffers
/// do not overlap each other or `costs`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_solve_assignment(
    costs: *const f64,
    rows: usize,
    columns: usize,
    config: *const RgsafemathAssignmentConfig,
    matched_rows: *mut usize,
    matched_columns: *mut usize,
    matched_cap: usize,
    matched_count: *mut usize,
    total: *mut f64,
    unique: *mut i32,
    solver_used: *mut i32,
    row_duals: *mut f64,
    column_duals: *mut f64,
    has_certificate: *mut i32,
    non_finite_index: *mut usize,
) -> i32 {
    status(|| unsafe {
        solve(
            costs,
            rows,
            columns,
            config,
            matched_rows,
            matched_columns,
            matched_cap,
            matched_count,
            total,
            unique,
            solver_used,
            row_duals,
            column_duals,
            has_certificate,
            non_finite_index,
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn solve(
    costs: *const f64,
    rows: usize,
    columns: usize,
    config: *const RgsafemathAssignmentConfig,
    matched_rows: *mut usize,
    matched_columns: *mut usize,
    matched_cap: usize,
    matched_count: *mut usize,
    total: *mut f64,
    unique: *mut i32,
    solver_used: *mut i32,
    row_duals: *mut f64,
    column_duals: *mut f64,
    has_certificate: *mut i32,
    non_finite_index: *mut usize,
) -> Result<(), i32> {
    let config = if config.is_null() {
        AssignmentConfig::default()
    } else {
        config_from(unsafe { load(config) }?)?
    };
    let len = rows.checked_mul(columns).ok_or(RGSAFEMATH_ERR_SHAPE)?;
    let pairs = rows.min(columns);
    if matched_cap < pairs {
        return Err(RGSAFEMATH_ERR_SHAPE);
    }
    // An empty side does not ask the caller for a dual buffer of the other side.
    let dual_rows = if pairs == 0 { 0 } else { rows };
    let dual_columns = if pairs == 0 { 0 } else { columns };
    let costs = unsafe { view(costs, len) }?;
    let outputs = [
        elem_span(matched_rows, pairs)?,
        elem_span(matched_columns, pairs)?,
        elem_span(matched_count, 1)?,
        elem_span(total, 1)?,
        optional_span(unique, 1)?,
        optional_span(solver_used, 1)?,
        optional_span(row_duals, dual_rows)?,
        optional_span(column_duals, dual_columns)?,
        optional_span(has_certificate, 1)?,
        optional_span(non_finite_index, 1)?,
    ];
    separate(&outputs, &[elem_span(costs.as_ptr(), len)?])?;
    let solved = catch_unwind(AssertUnwindSafe(|| {
        solve_assignment(costs, rows, columns, &config)
    }));
    let assignment = match solved {
        Ok(Ok(assignment)) => assignment,
        Ok(Err(err)) => {
            if let AssignmentError::NonFinite { index } = err {
                unsafe { store_optional(non_finite_index, &[index]) }?;
            }
            return Err(code(err));
        }
        Err(_) => return Err(RGSAFEMATH_ERR_NOT_CONVERGED),
    };
    if assignment.rows.len() != pairs || assignment.columns.len() != pairs {
        return Err(RGSAFEMATH_ERR_SHAPE);
    }
    let certificate = assignment.certificate.filter(|certificate| {
        certificate.row_duals().len() == rows && certificate.column_duals().len() == columns
    });
    unsafe {
        store(matched_rows, &assignment.rows)?;
        store(matched_columns, &assignment.columns)?;
        store(matched_count, &[pairs])?;
        store(total, &[assignment.total])?;
        let flag = match assignment.unique {
            None => -1,
            Some(false) => 0,
            Some(true) => 1,
        };
        store_optional(unique, &[flag])?;
        store_optional(solver_used, &[solver_code(assignment.solver)])?;
        store_optional(has_certificate, &[i32::from(certificate.is_some())])?;
        if let Some(certificate) = certificate {
            if !row_duals.is_null() {
                store(row_duals, certificate.row_duals())?;
            }
            if !column_duals.is_null() {
                store(column_duals, certificate.column_duals())?;
            }
        }
    }
    Ok(())
}

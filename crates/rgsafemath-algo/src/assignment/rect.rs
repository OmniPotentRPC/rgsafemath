// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
// Copyright (c) anneal developers
// Portions Copyright (c) 2022 Theochem @ Háskóli Íslands

//! Rectangular successive shortest paths.
//!
//! The square finite solver stays in [`super::square`]. This scan is the same scalar recurrence
//! with a column count that can differ from the row count, and with forbidden entries left out
//! of the scan. A tie still keeps the lowest column index.

use alloc::vec;
use alloc::vec::Vec;

pub(super) enum Fail {
    Infeasible,
    Overflow,
}

#[derive(Debug)]
pub(super) struct Scratch {
    cost: Vec<f64>,
    allowed: Vec<u8>,
    row_pot: Vec<f64>,
    col_pot: Vec<f64>,
    col_match: Vec<usize>,
    pred: Vec<usize>,
    min_red: Vec<f64>,
    used: Vec<u8>,
}

impl Scratch {
    pub(super) fn new() -> Self {
        Self {
            cost: Vec::new(),
            allowed: Vec::new(),
            row_pot: Vec::new(),
            col_pot: Vec::new(),
            col_match: Vec::new(),
            pred: Vec::new(),
            min_red: Vec::new(),
            used: Vec::new(),
        }
    }
}

pub(super) struct Solved {
    pub rows: Vec<usize>,
    pub columns: Vec<usize>,
    pub unique: bool,
    pub proved: bool,
    pub row_duals: Vec<f64>,
    pub col_duals: Vec<f64>,
}

pub(super) fn solve(
    scratch: &mut Scratch,
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    prove: bool,
) -> Result<Solved, Fail> {
    if rows <= cols {
        load(scratch, costs, allowed, rows, cols, false);
        let shift = orient_shift(&scratch.cost, &scratch.allowed, cols)?;
        apply_shift(&mut scratch.cost, &scratch.allowed, shift)?;
        let grown = augment(scratch, rows, cols)?;
        let col_of_row = grown.col_of_row;
        let mut row_duals = grown.row_duals;
        let mut col_duals = grown.col_duals;
        let mut matched_rows = Vec::with_capacity(rows);
        let mut matched_cols = Vec::with_capacity(rows);
        for (row, &column) in col_of_row.iter().enumerate() {
            matched_rows.push(row);
            matched_cols.push(column);
        }
        let (unique, proved) = if prove {
            restore_duals(&mut row_duals, &mut col_duals, shift)?;
            let unique = proves(
                costs,
                allowed,
                rows,
                cols,
                &row_duals,
                &col_duals,
                &matched_rows,
                &matched_cols,
            );
            let proved = unique
                && proves_bound(
                    costs,
                    allowed,
                    rows,
                    cols,
                    &row_duals,
                    &col_duals,
                    &matched_rows,
                    &matched_cols,
                );
            (unique, proved)
        } else {
            (false, false)
        };
        Ok(Solved {
            rows: matched_rows,
            columns: matched_cols,
            unique,
            proved,
            row_duals: if unique { row_duals } else { Vec::new() },
            col_duals: if unique { col_duals } else { Vec::new() },
        })
    } else {
        load(scratch, costs, allowed, rows, cols, true);
        let shift = orient_shift(&scratch.cost, &scratch.allowed, rows)?;
        apply_shift(&mut scratch.cost, &scratch.allowed, shift)?;
        let grown = augment(scratch, cols, rows)?;
        let col_of_new_row = grown.col_of_row;
        let row_duals_t = grown.row_duals;
        let col_duals_t = grown.col_duals;
        let mut pairs: Vec<(usize, usize)> = col_of_new_row
            .into_iter()
            .enumerate()
            .map(|(column, row)| (row, column))
            .collect();
        pairs.sort_unstable();
        let matched_rows: Vec<usize> = pairs.iter().map(|(row, _)| *row).collect();
        let matched_cols: Vec<usize> = pairs.iter().map(|(_, column)| *column).collect();
        // The transposed solve stores a row dual per original column.
        let mut row_duals = col_duals_t;
        let mut col_duals = row_duals_t;
        let (unique, proved) = if prove {
            restore_duals(&mut row_duals, &mut col_duals, shift)?;
            let unique = proves(
                costs,
                allowed,
                rows,
                cols,
                &row_duals,
                &col_duals,
                &matched_rows,
                &matched_cols,
            );
            let proved = unique
                && proves_bound(
                    costs,
                    allowed,
                    rows,
                    cols,
                    &row_duals,
                    &col_duals,
                    &matched_rows,
                    &matched_cols,
                );
            (unique, proved)
        } else {
            (false, false)
        };
        Ok(Solved {
            rows: matched_rows,
            columns: matched_cols,
            unique,
            proved,
            row_duals: if unique { row_duals } else { Vec::new() },
            col_duals: if unique { col_duals } else { Vec::new() },
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn proves(
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    matched_rows: &[usize],
    matched_columns: &[usize],
) -> bool {
    let want = rows.min(cols);
    if row_duals.len() != rows
        || col_duals.len() != cols
        || matched_rows.len() != want
        || matched_columns.len() != want
        || costs.len() != rows * cols
        || allowed.len() != costs.len()
    {
        return false;
    }
    let mut col_of_row = vec![usize::MAX; rows];
    let mut row_of_col = vec![usize::MAX; cols];
    for (&row, &column) in matched_rows.iter().zip(matched_columns.iter()) {
        if row >= rows || column >= cols {
            return false;
        }
        if col_of_row[row] != usize::MAX || row_of_col[column] != usize::MAX {
            return false;
        }
        if allowed[row * cols + column] == 0 {
            return false;
        }
        col_of_row[row] = column;
        row_of_col[column] = row;
    }
    if rows <= cols {
        if col_of_row.contains(&usize::MAX) {
            return false;
        }
    } else if row_of_col.contains(&usize::MAX) {
        return false;
    }
    let slack = noise_slack(costs, allowed);
    if !slack.is_finite()
        || !tight_and_feasible(
            costs,
            allowed,
            cols,
            row_duals,
            col_duals,
            &col_of_row,
            slack,
        )
    {
        return false;
    }
    if rows <= cols {
        no_cycle_or_free_column(
            costs,
            allowed,
            rows,
            cols,
            row_duals,
            col_duals,
            &col_of_row,
            &row_of_col,
            slack,
        )
    } else {
        for row in 0..rows {
            if col_of_row[row] != usize::MAX {
                continue;
            }
            for column in 0..cols {
                if allowed[row * cols + column] == 0 {
                    continue;
                }
                let reduced = costs[row * cols + column] - row_duals[row] - col_duals[column];
                if reduced <= slack {
                    return false;
                }
            }
        }
        no_cycle_or_free_column(
            costs,
            allowed,
            rows,
            cols,
            row_duals,
            col_duals,
            &col_of_row,
            &row_of_col,
            slack,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn proves_bound(
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    matched_rows: &[usize],
    matched_columns: &[usize],
) -> bool {
    let Some((col_of_row, row_of_col)) = read_matching(
        costs,
        allowed,
        rows,
        cols,
        row_duals,
        col_duals,
        matched_rows,
        matched_columns,
    ) else {
        return false;
    };
    let Some(margin) = residual(
        costs,
        allowed,
        rows,
        cols,
        row_duals,
        col_duals,
        &col_of_row,
        &row_of_col,
    ) else {
        return false;
    };
    let matched = rows.min(cols);
    let Some(cycle_limit) = super::bound::cycle_limit(matched, margin.epsilon, margin.rho) else {
        return false;
    };
    let Some(cycle_limit) = super::bound::plus_uniqueness_slack(cycle_limit, margin.scale) else {
        return false;
    };
    let penalty = if rows <= cols {
        column_penalty(col_duals, &row_of_col)
    } else {
        row_penalty(row_duals, &col_of_row)
    };
    let Some(penalty) = penalty else {
        return false;
    };
    let Some(free_limit) = super::bound::free_limit(matched, margin.epsilon, margin.rho, penalty)
    else {
        return false;
    };
    let Some(free_limit) = super::bound::plus_uniqueness_slack(free_limit, margin.scale) else {
        return false;
    };
    // Every unmatched edge clears its margin. No cheaper cycle or free path fits.
    if margin.min_cycle > cycle_limit && margin.min_free > free_limit {
        return true;
    }
    free_edges_clear(
        costs,
        allowed,
        rows,
        cols,
        row_duals,
        col_duals,
        &col_of_row,
        &row_of_col,
        free_limit,
    ) && no_alternating_cycle(
        costs,
        allowed,
        rows,
        cols,
        row_duals,
        col_duals,
        &col_of_row,
        &row_of_col,
        cycle_limit,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_matching(
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    matched_rows: &[usize],
    matched_columns: &[usize],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let want = rows.min(cols);
    if row_duals.len() != rows
        || col_duals.len() != cols
        || matched_rows.len() != want
        || matched_columns.len() != want
        || costs.len() != rows * cols
        || allowed.len() != costs.len()
    {
        return None;
    }
    let mut col_of_row = vec![usize::MAX; rows];
    let mut row_of_col = vec![usize::MAX; cols];
    for (&row, &column) in matched_rows.iter().zip(matched_columns.iter()) {
        if row >= rows || column >= cols {
            return None;
        }
        if col_of_row[row] != usize::MAX || row_of_col[column] != usize::MAX {
            return None;
        }
        if allowed[row * cols + column] == 0 {
            return None;
        }
        col_of_row[row] = column;
        row_of_col[column] = row;
    }
    if rows <= cols {
        if col_of_row.contains(&usize::MAX) {
            return None;
        }
    } else if row_of_col.contains(&usize::MAX) {
        return None;
    }
    Some((col_of_row, row_of_col))
}

struct Margin {
    epsilon: f64,
    rho: f64,
    /// `max(1, max |c|)` over allowed entries.
    scale: f64,
    min_cycle: f64,
    min_free: f64,
}

#[allow(clippy::too_many_arguments)]
fn residual(
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    col_of_row: &[usize],
    row_of_col: &[usize],
) -> Option<Margin> {
    let mut epsilon = 0.0_f64;
    let mut rho = 0.0_f64;
    let mut min_cycle = f64::INFINITY;
    let mut min_free = f64::INFINITY;
    let mut scale = 1.0_f64;
    let wide = rows <= cols;
    let rounding = super::bound::rounding_scale();
    for (row, &row_dual) in row_duals.iter().enumerate() {
        let base = row * cols;
        let row_free = col_of_row[row] == usize::MAX;
        for column in 0..cols {
            if allowed[base + column] == 0 {
                continue;
            }
            let cost = costs[base + column];
            scale = scale.max(cost.abs());
            let reduced = cost - row_dual - col_duals[column];
            if !reduced.is_finite() {
                return None;
            }
            if col_of_row[row] == column {
                epsilon = epsilon.max(reduced.abs());
            } else {
                let free = if wide {
                    row_of_col[column] == usize::MAX
                } else {
                    row_free
                };
                if free {
                    min_free = min_free.min(reduced);
                } else {
                    min_cycle = min_cycle.min(reduced);
                }
                epsilon = epsilon.max((-reduced).max(0.0));
            }
            rho = rho.max(
                rounding * (cost.abs() + row_dual.abs() + col_duals[column].abs())
                    + f64::MIN_POSITIVE,
            );
        }
    }
    (epsilon.is_finite() && rho.is_finite() && scale.is_finite()).then_some(Margin {
        epsilon,
        scale,
        rho,
        min_cycle,
        min_free,
    })
}

fn column_penalty(col_duals: &[f64], row_of_col: &[usize]) -> Option<f64> {
    let mut max_matched = f64::NEG_INFINITY;
    let mut min_free = f64::INFINITY;
    let mut any_free = false;
    let mut any_matched = false;
    for (column, &dual) in col_duals.iter().enumerate() {
        if !dual.is_finite() {
            return None;
        }
        if row_of_col[column] == usize::MAX {
            any_free = true;
            min_free = min_free.min(dual);
        } else {
            any_matched = true;
            max_matched = max_matched.max(dual);
        }
    }
    if !any_free || !any_matched {
        return Some(0.0);
    }
    super::bound::dual_penalty(max_matched, min_free)
}

fn row_penalty(row_duals: &[f64], col_of_row: &[usize]) -> Option<f64> {
    let mut max_matched = f64::NEG_INFINITY;
    let mut min_free = f64::INFINITY;
    let mut any_free = false;
    let mut any_matched = false;
    for (row, &dual) in row_duals.iter().enumerate() {
        if !dual.is_finite() {
            return None;
        }
        if col_of_row[row] == usize::MAX {
            any_free = true;
            min_free = min_free.min(dual);
        } else {
            any_matched = true;
            max_matched = max_matched.max(dual);
        }
    }
    if !any_free || !any_matched {
        return Some(0.0);
    }
    super::bound::dual_penalty(max_matched, min_free)
}

#[allow(clippy::too_many_arguments)]
fn free_edges_clear(
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    col_of_row: &[usize],
    row_of_col: &[usize],
    free_limit: f64,
) -> bool {
    if !free_limit.is_finite() {
        return false;
    }
    if rows <= cols {
        for row in 0..rows {
            let matched = col_of_row[row];
            let base = row * cols;
            for column in 0..cols {
                if column == matched
                    || allowed[base + column] == 0
                    || row_of_col[column] != usize::MAX
                {
                    continue;
                }
                let reduced = costs[base + column] - row_duals[row] - col_duals[column];
                if !reduced.is_finite() {
                    return false;
                }
                if reduced <= free_limit {
                    return false;
                }
            }
        }
        return true;
    }
    for row in 0..rows {
        if col_of_row[row] != usize::MAX {
            continue;
        }
        let base = row * cols;
        for column in 0..cols {
            if allowed[base + column] == 0 {
                continue;
            }
            let reduced = costs[base + column] - row_duals[row] - col_duals[column];
            if !reduced.is_finite() {
                return false;
            }
            if reduced <= free_limit {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn no_alternating_cycle(
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    col_of_row: &[usize],
    row_of_col: &[usize],
    limit: f64,
) -> bool {
    if !limit.is_finite() {
        return false;
    }
    let mut nodes = Vec::with_capacity(rows.min(cols));
    let mut index_of = vec![usize::MAX; rows];
    for row in 0..rows {
        if col_of_row[row] != usize::MAX {
            index_of[row] = nodes.len();
            nodes.push(row);
        }
    }
    let n = nodes.len();
    let mut offsets = Vec::with_capacity(n + 1);
    let mut edges = Vec::new();
    offsets.push(0);
    for &row in &nodes {
        let matched = col_of_row[row];
        let base = row * cols;
        for column in 0..cols {
            if column == matched || allowed[base + column] == 0 {
                continue;
            }
            let reduced = costs[base + column] - row_duals[row] - col_duals[column];
            if !reduced.is_finite() {
                return false;
            }
            if reduced > limit {
                continue;
            }
            let other = row_of_col[column];
            if other == usize::MAX || index_of[other] == usize::MAX {
                continue;
            }
            edges.push(index_of[other]);
        }
        offsets.push(edges.len());
    }
    let mut color = vec![0u8; n];
    let mut stack = Vec::new();
    for start in 0..n {
        if color[start] != 0 {
            continue;
        }
        color[start] = 1;
        stack.push((start, 0usize));
        while let Some((node, edge)) = stack.pop() {
            let degree = offsets[node + 1] - offsets[node];
            if edge == degree {
                color[node] = 2;
                continue;
            }
            stack.push((node, edge + 1));
            let next = edges[offsets[node] + edge];
            if color[next] == 1 {
                return false;
            }
            if color[next] == 0 {
                color[next] = 1;
                stack.push((next, 0));
            }
        }
    }
    true
}

fn tight_and_feasible(
    costs: &[f64],
    allowed: &[u8],
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    col_of_row: &[usize],
    slack: f64,
) -> bool {
    for (row, duals) in row_duals.iter().enumerate() {
        let base = row * cols;
        for column in 0..cols {
            if allowed[base + column] == 0 {
                continue;
            }
            let reduced = costs[base + column] - duals - col_duals[column];
            let holds = if col_of_row[row] == column {
                reduced.abs() <= slack
            } else {
                reduced >= -slack
            };
            if !holds {
                return false;
            }
        }
    }
    true
}

fn noise_slack(costs: &[f64], allowed: &[u8]) -> f64 {
    let mut scale = 1.0_f64;
    for (&cost, &keep) in costs.iter().zip(allowed.iter()) {
        if keep != 0 {
            scale = scale.max(cost.abs());
        }
    }
    1.0e-8 * (1.0 + scale)
}

#[allow(clippy::too_many_arguments)]
fn no_cycle_or_free_column(
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    row_duals: &[f64],
    col_duals: &[f64],
    col_of_row: &[usize],
    row_of_col: &[usize],
    slack: f64,
) -> bool {
    // Only matched rows are nodes. A free column within the slack is another matching.
    let mut nodes = Vec::with_capacity(rows.min(cols));
    let mut index_of = vec![usize::MAX; rows];
    for row in 0..rows {
        if col_of_row[row] != usize::MAX {
            index_of[row] = nodes.len();
            nodes.push(row);
        }
    }
    let n = nodes.len();
    let mut offsets = Vec::with_capacity(n + 1);
    let mut edges = Vec::new();
    offsets.push(0);
    for &row in &nodes {
        let matched = col_of_row[row];
        let row_pot = row_duals[row];
        let base = row * cols;
        for column in 0..cols {
            if column == matched || allowed[base + column] == 0 {
                continue;
            }
            let reduced = costs[base + column] - row_pot - col_duals[column];
            if reduced > slack {
                continue;
            }
            let other = row_of_col[column];
            if other == usize::MAX {
                return false;
            }
            edges.push(index_of[other]);
        }
        offsets.push(edges.len());
    }
    let mut color = vec![0u8; n];
    let mut stack = Vec::new();
    for start in 0..n {
        if color[start] != 0 {
            continue;
        }
        color[start] = 1;
        stack.push((start, 0usize));
        while let Some((node, edge)) = stack.pop() {
            let degree = offsets[node + 1] - offsets[node];
            if edge == degree {
                color[node] = 2;
                continue;
            }
            stack.push((node, edge + 1));
            let next = edges[offsets[node] + edge];
            if color[next] == 1 {
                return false;
            }
            if color[next] == 0 {
                color[next] = 1;
                stack.push((next, 0));
            }
        }
    }
    true
}

/// Power of two that keeps a sum of `width` largest-magnitude entries finite.
///
/// Zero when the entries are already in that range. A negligible entry may
/// flush to zero. That flush is not [`Fail::Overflow`].
fn orient_shift(cost: &[f64], allowed: &[u8], width: usize) -> Result<i32, Fail> {
    let mut max_exp = i32::MIN;
    let mut any = false;
    for (&value, &keep) in cost.iter().zip(allowed.iter()) {
        if keep == 0 || value == 0.0 {
            continue;
        }
        if !value.is_finite() {
            return Err(Fail::Overflow);
        }
        any = true;
        max_exp = max_exp.max(floor_log2(value));
    }
    if !any {
        return Ok(0);
    }
    let spare = 1022 - bits_for(width) - 8;
    if max_exp <= spare {
        return Ok(0);
    }
    Ok(spare - max_exp)
}

fn bits_for(width: usize) -> i32 {
    let width = width.max(1);
    i32::try_from(usize::BITS - width.leading_zeros()).unwrap_or(1022)
}

fn apply_shift(cost: &mut [f64], allowed: &[u8], shift: i32) -> Result<(), Fail> {
    if shift == 0 {
        return Ok(());
    }
    for (value, &keep) in cost.iter_mut().zip(allowed.iter()) {
        if keep == 0 || *value == 0.0 {
            continue;
        }
        *value = scale_pow2(*value, shift).ok_or(Fail::Overflow)?;
    }
    Ok(())
}

fn restore_duals(row_duals: &mut [f64], col_duals: &mut [f64], shift: i32) -> Result<(), Fail> {
    if shift == 0 {
        return Ok(());
    }
    for dual in row_duals.iter_mut().chain(col_duals.iter_mut()) {
        *dual = scale_pow2(*dual, -shift).ok_or(Fail::Overflow)?;
    }
    Ok(())
}

fn floor_log2(value: f64) -> i32 {
    let bits = value.abs().to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let frac = bits & ((1u64 << 52) - 1);
        let lead = 63 - frac.leading_zeros() as i32;
        lead - 1074
    } else {
        biased - 1023
    }
}

fn scale_pow2(value: f64, shift: i32) -> Option<f64> {
    if value == 0.0 || shift == 0 {
        return Some(value);
    }
    let negative = value.is_sign_negative();
    let bits = value.abs().to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac_bits = bits & ((1u64 << 52) - 1);
    let (exp, frac) = if biased == 0 {
        let lead = 63 - frac_bits.leading_zeros() as i32;
        let aligned = (frac_bits << (52 - lead)) & ((1u64 << 52) - 1);
        (lead - 1074, aligned)
    } else {
        (biased - 1023, frac_bits)
    };
    let new_exp = exp + shift;
    if new_exp > 1023 {
        return None;
    }
    let magnitude = if new_exp >= -1022 {
        let encoded = ((new_exp + 1023) as u64) << 52;
        f64::from_bits(encoded | frac)
    } else {
        let width = (-1022 - new_exp) as u32;
        let magnitude = if width >= 64 {
            0
        } else {
            ((1u64 << 52) | frac) >> width
        };
        f64::from_bits(magnitude)
    };
    Some(if negative { -magnitude } else { magnitude })
}

fn load(
    scratch: &mut Scratch,
    costs: &[f64],
    allowed: &[u8],
    rows: usize,
    cols: usize,
    transpose: bool,
) {
    let n = rows * cols;
    scratch.cost.resize(n, 0.0);
    scratch.allowed.resize(n, 0);
    if !transpose {
        scratch.cost[..n].copy_from_slice(costs);
        scratch.allowed[..n].copy_from_slice(allowed);
        return;
    }
    for row in 0..rows {
        for column in 0..cols {
            let from = row * cols + column;
            let to = column * rows + row;
            scratch.cost[to] = costs[from];
            scratch.allowed[to] = allowed[from];
        }
    }
}

struct Grown {
    col_of_row: Vec<usize>,
    row_duals: Vec<f64>,
    col_duals: Vec<f64>,
}

fn augment(scratch: &mut Scratch, rows: usize, cols: usize) -> Result<Grown, Fail> {
    let width = cols + 1;
    scratch.row_pot.resize(rows + 1, 0.0);
    scratch.col_pot.resize(width, 0.0);
    scratch.col_match.resize(width, 0);
    scratch.pred.resize(width, 0);
    scratch.min_red.resize(width, 0.0);
    scratch.used.resize(width, 0);
    scratch.row_pot[..rows + 1].fill(0.0);
    scratch.col_pot[..width].fill(0.0);
    scratch.col_match[..width].fill(0);

    for row in 1..=rows {
        scratch.col_match[0] = row;
        let mut column = 0usize;
        scratch.min_red[..width].fill(f64::INFINITY);
        scratch.used[..width].fill(0);
        let mut guard = 0usize;
        loop {
            guard += 1;
            if guard > width {
                return Err(Fail::Overflow);
            }
            scratch.used[column] = 1;
            let matched_row = scratch.col_match[column];
            let row_dual = scratch.row_pot[matched_row];
            let base = (matched_row - 1) * cols;
            let mut delta = f64::INFINITY;
            let mut next_column = 0usize;
            let mut saw_allowed = false;
            for candidate in 1..=cols {
                if scratch.used[candidate] != 0 {
                    continue;
                }
                let slot = base + candidate - 1;
                if scratch.allowed[slot] != 0 {
                    saw_allowed = true;
                    let reduced = scratch.cost[slot] - row_dual - scratch.col_pot[candidate];
                    if !reduced.is_finite() {
                        return Err(Fail::Overflow);
                    }
                    if reduced < scratch.min_red[candidate] {
                        scratch.min_red[candidate] = reduced;
                        scratch.pred[candidate] = column;
                    }
                }
                // A price written by an earlier row on this path stays eligible
                // when the current row has no edge into that column.
                if scratch.min_red[candidate] < delta {
                    delta = scratch.min_red[candidate];
                    next_column = candidate;
                }
            }
            if next_column == 0 || !delta.is_finite() {
                return Err(if saw_allowed {
                    Fail::Overflow
                } else {
                    Fail::Infeasible
                });
            }
            for index in 0..=cols {
                if scratch.used[index] == 1 {
                    let matched = scratch.col_match[index];
                    scratch.row_pot[matched] += delta;
                    scratch.col_pot[index] -= delta;
                    if !scratch.row_pot[matched].is_finite() || !scratch.col_pot[index].is_finite()
                    {
                        return Err(Fail::Overflow);
                    }
                } else {
                    scratch.min_red[index] -= delta;
                }
            }
            column = next_column;
            if scratch.col_match[column] == 0 {
                break;
            }
        }
        while column != 0 {
            let previous = scratch.pred[column];
            scratch.col_match[column] = scratch.col_match[previous];
            column = previous;
        }
    }

    let mut col_of_row = vec![usize::MAX; rows];
    let mut seen = vec![0u8; rows];
    for (column, &row) in scratch.col_match.iter().enumerate().skip(1).take(cols) {
        if row == 0 {
            continue;
        }
        if row > rows || seen[row - 1] != 0 {
            return Err(Fail::Overflow);
        }
        seen[row - 1] = 1;
        col_of_row[row - 1] = column - 1;
    }
    if seen.contains(&0) {
        return Err(Fail::Infeasible);
    }
    Ok(Grown {
        col_of_row,
        row_duals: scratch.row_pot[1..=rows].to_vec(),
        col_duals: scratch.col_pot[1..=cols].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::scale_pow2;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn powers_of_two_round_trip() {
        let value = 3.5;
        let scaled = scale_pow2(value, 80).unwrap();
        assert_eq!(scaled.to_bits(), (value * 2f64.powi(80)).to_bits());
        assert_eq!(scale_pow2(scaled, -80).unwrap().to_bits(), value.to_bits());
        assert_eq!(scale_pow2(-0.0, 3).unwrap().to_bits(), (-0.0f64).to_bits());
        assert!(scale_pow2(1.0e300, 40).is_none());
        let tiny = f64::from_bits(1);
        let lifted = scale_pow2(tiny, 20).unwrap();
        assert_eq!(lifted.to_bits(), (tiny * 1_048_576.0).to_bits());
    }

    fn zero_dual_attack(kind: &str) -> (Vec<f64>, usize, usize) {
        let slack = 1.0e-8 * (1.0 + 40.0);
        let (rows, cols) = if kind == "cycle" { (3, 3) } else { (3, 4) };
        let mut costs = vec![40.0; rows * cols];
        for index in 0..3 {
            costs[index * cols + index] = if kind == "path" { slack } else { 0.0 };
        }
        if kind == "cycle" {
            costs[1] = slack + 1.0e-9;
            costs[cols + 2] = -slack;
            costs[2 * cols] = -slack;
        } else {
            costs[1] = -slack;
            costs[cols + 2] = -slack;
            costs[2 * cols + 3] = 2.5 * slack;
        }
        (costs, rows, cols)
    }

    #[test]
    fn a_planted_cycle_and_a_planted_path_are_not_proofs() {
        for kind in ["cycle", "path"] {
            let (costs, rows, cols) = zero_dual_attack(kind);
            let allowed = vec![1u8; costs.len()];
            let row_duals = vec![0.0; rows];
            let col_duals = vec![0.0; cols];
            let matched_rows = vec![0usize, 1, 2];
            let matched_cols = vec![0usize, 1, 2];
            let identity: f64 = (0..3).map(|index| costs[index * cols + index]).sum();
            let other: f64 = if kind == "cycle" {
                costs[1] + costs[cols + 2] + costs[2 * cols]
            } else {
                costs[1] + costs[cols + 2] + costs[2 * cols + 3]
            };
            assert!(other < identity, "{kind} other {other} identity {identity}");
            assert!(
                !super::proves_bound(
                    &costs,
                    &allowed,
                    rows,
                    cols,
                    &row_duals,
                    &col_duals,
                    &matched_rows,
                    &matched_cols,
                ),
                "{kind} bound"
            );
        }
    }
}

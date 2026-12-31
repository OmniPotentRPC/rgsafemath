// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Dense bipartite assignment.
//!
//! `costs` is row-major, `rows` by `columns`. The solver matches `min(rows, columns)` pairs.
//! An empty side is an empty matching whose total is 0, under every solver.
//! The other side may be any `usize`. The call does not allocate storage for that side.
//! A certificate is omitted, because its duals would hold one entry per row and per column.
//! A length that is not `rows * columns`, or a product that does not fit in `usize`, is
//! [`AssignmentError::Shape`].
//!
//! # Tie break
//!
//! On a square finite matrix, [`Objective::Minimize`] with [`Solver::Crossover`] `{ from: 98 }`
//! returns the walk's permutation below 98, unless [`Guard::Repair`] replaces it, and the
//! successive shortest-path permutation at 98 and above. [`Solver::ShortestPaths`] is that shortest-path
//! permutation at every size. [`Solver::KuhnMunkres`] is the walk at every square size that has
//! no forbidden pair. The scalar scan and the AVX2 scan return the same permutation.
//! The shortest-path scan replaces a stored reduced cost only when the new one is strictly
//! smaller, and a tie keeps the lowest column index.
//!
//! [`Objective::Maximize`] negates every finite cost. Negation is exact. The total is the
//! left-to-right sum of the matched input entries in ascending row order, in the sign of the
//! input. A non-finite sum is returned as a non-finite total, not as [`AssignmentError::Overflow`].
//! [`minimum_cost_assignment`] returns the permutation either way.
//!
//! A rectangular matrix, and a square matrix with a forbidden pair, use the shortest-path scan.
//! When there are more rows than columns the matrix is transposed first, so a tie breaks toward
//! the lowest row index. [`Solver::KuhnMunkres`] rejects a non-empty matrix of either kind with
//! [`AssignmentError::Unsupported`].
//!
//! # Near ties
//!
//! The walk below [`SHORTEST_PATH_FROM`] treats an edge as tight when the absolute
//! reduced cost is at most `1e-9 * max(1, max |c|)`. One enormous entry raises that
//! tolerance above the rest of the matrix, and a matrix whose entries all lie below 1
//! keeps the floor of 1. Either case can return a matching that is not optimal.
//!
//! [`Guard::Repair`] is the default. It keeps the walk's permutation unless that
//! permutation costs more than the successive shortest-path permutation by more than
//! `n * 1e-9 * magnitude + 8 n ε * magnitude`. `magnitude` is the largest absolute
//! cost that remains after a tier more than `1e11` above both 1 and the next lower
//! tier is left out. Magnitudes within a factor of `1e6` are one tier, and the same
//! test repeats. The floor of 1 is not used. When the largest magnitude is at most
//! `1e11`, that magnitude is the scale and the excess is the plain sum of those
//! differences. Above that, the excess is the exact sum of the walk entries and
//! the negated shortest-path entries, and the scale is the full remaining magnitude.
//! An exact sum past the largest finite value is infinite and exceeds any finite slack.
//! The replacement is reported as [`Solver::ShortestPaths`], with that path's
//! uniqueness and certificate. [`Guard::Preserve`] skips the comparison.
//!
//! A difference near `1e-12` on costs near 1 stays with the walk, including
//! `[[1, 1 + 1e-12], [1 + 1e-12, 1]]`. An exact tie stays with the walk, including
//! a symmetric cluster. The `1e-12` off-diagonal of a 2 by 2 zero matrix is repaired.
//! One `1e100` among small integers is repaired, and so is a sentinel of `1e12` or
//! `1e15`. A matrix with at least half of its entries equal to `1e100` is repaired.
//! One `1e100` beside costs near `1e-12` is repaired. A matrix that mixes a cost of
//! 1 with gaps near `1e-12` is left on the walk.
//!
//! The uniqueness slack is `1e-8 * (1 + max(1, max |c|))` over the finite entries the scan reads.
//! This is the dense-scan slack: another matching is reported when an alternating cycle, a move
//! onto a free column, or a move from a free row, uses only reduced costs at most that slack.
//! On square input, [`Solver::ShortestPaths`] reports that slack as [`Assignment::unique`] when
//! uniqueness was requested. Below 98 the default path reports that bit when the walk and the
//! shortest path agree, or when the repair takes the shortest path. A walk that differs and
//! stays inside the slack is not reported as unique.
//!
//! A Kuhn-Munkres certificate is issued when the square separation holds, at every size.
//! Below 98 the default path does that whenever separation holds.
//! If the dense-scan slack is false, [`Detail::Uniqueness`] and [`Detail::Certificate`] still
//! report that optimum as unique, and the certificate stays present.
//! On that path [`Certificate::certifies`] is the separation test and nothing stricter: the
//! alternating-cycle test on the stored duals, with no extra feasibility or tightness test.
//! A shortest-path certificate uses the measured dual residual, the rounding of `c - u - v`,
//! the dual gap of a free row or a free column, and the uniqueness slack on top of that bound.
//! When every unmatched reduced cost clears that margin the check accepts after one pass over
//! the entries. It searches the alternating graph only when some reduced cost is inside the margin.
//! The two detail settings report the same uniqueness flag.
//! A stored certificate has that flag true.
//! [`Detail::Matching`] leaves uniqueness and duals unset.
//!
//! # Scale
//!
//! Wide ranges are ordinary input. A squared distance near a converged fit may put `1e-30`
//! beside `10`. The square finite path does not rescale. A rectangular or forbidden scan scales
//! by a power of two only far enough that a sum of the largest entries stays finite, then
//! restores duals to the units of the input costs. An entry far below the rounding of the largest
//! may flush to zero. That flush is not an error. Shortest-path optimality holds up to rounding
//! relative to the largest magnitude. When every perfect matching must use entries near `1e308`,
//! shortest paths can miss a better finite part.
//! `[[1, 1e308, 1e308], [2, 1e308, 1e308], [0, 1e308, 1e308]]` is that case, and
//! [`Guard::Repair`] keeps the walk. [`AssignmentError::Overflow`] is reserved for a solve whose
//! own arithmetic leaves binary64.
//!
//! [`Objective::Maximize`] on a square finite matrix runs the configured solver on the negated
//! costs. Under [`Guard::Preserve`], [`Solver::KuhnMunkres`] stays the walk. Under
//! [`Guard::Repair`], a walk total past the slack reports [`Solver::ShortestPaths`].
//! The walk can stop early. [`Stall::Refuse`] returns [`AssignmentError::Stalled`].
//! [`Stall::Fallback`] solves that matrix by shortest paths when the scan succeeds, and reports
//! [`Solver::ShortestPaths`]. When that scan fails too, the error is [`AssignmentError::Overflow`].
//! The fallback does not replace a permutation the walk already returned.
//!
//! The square solvers keep the MIT notice in `LICENSE-ANNEAL.txt`.

use alloc::vec;
use alloc::vec::Vec;

mod bound;
mod guard;
mod rect;
mod square;

/// First square order whose default solver is successive shortest paths.
pub const SHORTEST_PATH_FROM: usize = 98;

/// Whether the matched sum is minimised or maximised.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Objective {
    /// Minimise the matched sum. This is the default.
    #[default]
    Minimize,
    /// Maximise the matched sum by exact negation.
    Maximize,
}

/// Which algorithm produces the matching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// Kuhn-Munkres below `from`, successive shortest paths at `from` and above.
    Crossover {
        /// First order solved by successive shortest paths.
        from: usize,
    },
    /// The column-first Kuhn-Munkres walk. Square matrices without forbidden pairs only.
    KuhnMunkres,
    /// Successive shortest paths at every size.
    ShortestPaths,
}

impl Default for Solver {
    fn default() -> Self {
        Self::Crossover {
            from: SHORTEST_PATH_FROM,
        }
    }
}

/// How much of the optimum to compute.
///
/// Each level includes the one before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Detail {
    /// The matching, the total, and the solver. This is the default.
    #[default]
    Matching,
    /// [`Detail::Matching`] plus [`Assignment::unique`].
    Uniqueness,
    /// [`Detail::Uniqueness`] plus [`Assignment::certificate`] when the stored duals prove the
    /// matching. A true uniqueness flag can leave [`Assignment::certificate`] empty.
    /// The uniqueness flag matches [`Detail::Uniqueness`].
    Certificate,
}

/// What a non-finite cost means.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NonFinite {
    /// Reject every NaN and every infinity. This is the default.
    #[default]
    Reject,
    /// `+inf` under [`Objective::Minimize`], and `-inf` under [`Objective::Maximize`], is a
    /// forbidden pair. NaN and the opposite infinity are still [`AssignmentError::NonFinite`].
    Forbid,
}

/// What to do when the Kuhn-Munkres walk stops early.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stall {
    /// Return [`AssignmentError::Stalled`].
    Refuse,
    /// Solve the same matrix by shortest paths. This is the default.
    #[default]
    Fallback,
}

/// Whether a coarse walk tolerance may be replaced by shortest paths.
///
/// Discriminant 0 is [`Guard::Repair`], the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Guard {
    /// Keep the walk unless it costs more than shortest paths by more than the bulk slack.
    #[default]
    Repair,
    /// Return the walk's permutation unchanged.
    Preserve,
}

/// Objective, solver, detail, non-finite policy, stall policy, and guard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssignmentConfig {
    /// Minimise or maximise.
    pub objective: Objective,
    /// Algorithm selection.
    pub solver: Solver,
    /// Matching, uniqueness, or a certificate.
    pub detail: Detail,
    /// Reject non-finite costs, or forbid one signed infinity.
    pub non_finite: NonFinite,
    /// Walk failure policy.
    pub stall: Stall,
    /// Coarse-tolerance replacement. The default is [`Guard::Repair`].
    pub guard: Guard,
}

impl AssignmentConfig {
    /// Returns a copy with `objective` set.
    #[must_use]
    pub const fn with_objective(mut self, objective: Objective) -> Self {
        self.objective = objective;
        self
    }

    /// Returns a copy with `solver` set.
    #[must_use]
    pub const fn with_solver(mut self, solver: Solver) -> Self {
        self.solver = solver;
        self
    }

    /// Returns a copy with `detail` set.
    #[must_use]
    pub const fn with_detail(mut self, detail: Detail) -> Self {
        self.detail = detail;
        self
    }

    /// Returns a copy with `non_finite` set.
    #[must_use]
    pub const fn with_non_finite(mut self, non_finite: NonFinite) -> Self {
        self.non_finite = non_finite;
        self
    }

    /// Returns a copy with `stall` set.
    #[must_use]
    pub const fn with_stall(mut self, stall: Stall) -> Self {
        self.stall = stall;
        self
    }

    /// Returns a copy with `guard` set.
    #[must_use]
    pub const fn with_guard(mut self, guard: Guard) -> Self {
        self.guard = guard;
        self
    }
}

/// Why [`solve_assignment`] refused the matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignmentError {
    /// The slice length is not `rows * columns`, or that product overflows `usize`.
    Shape,
    /// Entry `index` is NaN, or it is an infinity this configuration does not forbid.
    NonFinite {
        /// Row-major index of the first rejected entry.
        index: usize,
    },
    /// Kuhn-Munkres was asked for a rectangular matrix or a forbidden pair.
    Unsupported,
    /// No matching of `min(rows, columns)` allowed pairs exists.
    Infeasible,
    /// The Kuhn-Munkres walk stopped before a perfect matching.
    Stalled,
    /// A dual step is not finite, or a rectangular range does not fit after scaling.
    Overflow,
}

impl core::fmt::Display for AssignmentError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("the cost slice does not have rows times columns entries"),
            Self::NonFinite { index } => {
                write!(
                    f,
                    "cost {index} is not a finite number this configuration accepts"
                )
            }
            Self::Unsupported => f.write_str("the Kuhn-Munkres walk does not accept this matrix"),
            Self::Infeasible => f.write_str("no matching covers the shorter side"),
            Self::Stalled => f.write_str("the Kuhn-Munkres walk stopped before a perfect matching"),
            Self::Overflow => f.write_str("the assignment arithmetic left binary64"),
        }
    }
}

impl core::error::Error for AssignmentError {}

/// One optimum of a dense assignment problem.
#[derive(Clone, Debug, PartialEq)]
pub struct Assignment {
    /// Matched rows, in ascending order.
    pub rows: Vec<usize>,
    /// `columns[i]` is matched to `rows[i]`.
    pub columns: Vec<usize>,
    /// Left-to-right sum of the matched input entries, in ascending row order.
    ///
    /// The sum may be non-finite when the matching itself was found.
    pub total: f64,
    /// `None` at [`Detail::Matching`].
    pub unique: Option<bool>,
    /// Present at [`Detail::Certificate`] when the stored duals prove the matching.
    ///
    /// On the walk, that proof is the square separation. On the other scans it is the measured
    /// residual, the rounding of `c - u - v`, the dual gap of a free row or a free column, and the
    /// uniqueness slack. A true uniqueness flag can leave this field empty.
    pub certificate: Option<Certificate>,
    /// [`Solver::KuhnMunkres`] or [`Solver::ShortestPaths`], whichever tie break decided.
    pub solver: Solver,
}

/// Duals that force one matching.
///
/// The fields stay private.
#[derive(Clone, Debug, PartialEq)]
pub struct Certificate {
    row_duals: Vec<f64>,
    col_duals: Vec<f64>,
    rows: usize,
    cols: usize,
    objective: Objective,
    non_finite: NonFinite,
    solver: Solver,
    proof: Proof,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proof {
    /// Walk separation on a square matrix, at every size.
    KuhnMunkres,
    /// Dense-scan slack, including a free column or a free row.
    DenseScan,
}

impl Certificate {
    /// One dual per row, in the caller's orientation.
    ///
    /// Under [`Objective::Maximize`] these are the duals of the negated costs.
    #[must_use]
    pub fn row_duals(&self) -> &[f64] {
        &self.row_duals
    }

    /// One dual per column, in the caller's orientation.
    ///
    /// Under [`Objective::Maximize`] these are the duals of the negated costs.
    #[must_use]
    pub fn column_duals(&self) -> &[f64] {
        &self.col_duals
    }

    /// Duals of the transposed costs. The matching of that problem is the inverse.
    #[must_use]
    pub fn transposed(&self) -> Certificate {
        Certificate {
            row_duals: self.col_duals.clone(),
            col_duals: self.row_duals.clone(),
            rows: self.cols,
            cols: self.rows,
            objective: self.objective,
            non_finite: self.non_finite,
            solver: self.solver,
            proof: self.proof,
        }
    }

    fn blank() -> Self {
        Self {
            row_duals: Vec::new(),
            col_duals: Vec::new(),
            rows: 0,
            cols: 0,
            objective: Objective::Minimize,
            non_finite: NonFinite::Reject,
            solver: Solver::ShortestPaths,
            proof: Proof::DenseScan,
        }
    }

    fn adopt(&mut self, src: Certificate) {
        self.row_duals.clear();
        self.row_duals.extend_from_slice(&src.row_duals);
        self.col_duals.clear();
        self.col_duals.extend_from_slice(&src.col_duals);
        self.rows = src.rows;
        self.cols = src.cols;
        self.objective = src.objective;
        self.non_finite = src.non_finite;
        self.solver = src.solver;
        self.proof = src.proof;
    }

    /// Whether these duals force `matched_rows` and `matched_columns` on `costs`.
    ///
    /// The pairs are those of [`Assignment`]: `matched_columns[i]` belongs to `matched_rows[i]`.
    /// A Kuhn-Munkres certificate uses the square separation test and nothing stricter.
    /// A shortest-path certificate bounds every other matching from the measured dual residual,
    /// the rounding of each reduced cost, the dual gap of a free row or a free column, and
    /// the uniqueness slack `1e-8 * (1 + max(1, max |c|))` on top of that bound.
    /// The check reads the stored duals. Duals are in the units of the input costs.
    /// Under [`Objective::Maximize`] they are the duals of the negated costs.
    #[must_use]
    pub fn certifies(
        &self,
        costs: &[f64],
        rows: usize,
        columns: usize,
        matched_rows: &[usize],
        matched_columns: &[usize],
    ) -> bool {
        if rows != self.rows || columns != self.cols {
            return false;
        }
        if rows.checked_mul(columns) != Some(costs.len()) {
            return false;
        }
        if matched_rows.len() != matched_columns.len() || matched_rows.len() != rows.min(columns) {
            return false;
        }
        if rows.min(columns) == 0 {
            return matched_rows.is_empty()
                && matched_columns.is_empty()
                && self.row_duals.len() == rows
                && self.col_duals.len() == columns;
        }
        let (working, allowed) = match working_costs(costs, self.objective, self.non_finite) {
            Some(pair) => pair,
            None => return false,
        };
        let pairs = match ordered_pairs(matched_rows, matched_columns, rows, columns) {
            Some(pairs) => pairs,
            None => return false,
        };
        if !pairs_allowed(&allowed, columns, &pairs) {
            return false;
        }
        match self.proof {
            Proof::KuhnMunkres => {
                if rows != columns || allowed.contains(&0) {
                    return false;
                }
                let mut perm = vec![0usize; rows];
                for (row, column) in pairs {
                    perm[row] = column;
                }
                let mut row_full = Vec::with_capacity(rows + 1);
                let mut col_full = Vec::with_capacity(rows + 1);
                row_full.push(0.0);
                col_full.push(0.0);
                row_full.extend_from_slice(&self.row_duals);
                col_full.extend_from_slice(&self.col_duals);
                square::km_separation_holds(&working, rows, &perm, &row_full, &col_full)
            }
            Proof::DenseScan => {
                if rows == columns && allowed.iter().all(|&flag| flag != 0) {
                    let mut perm = vec![0usize; rows];
                    for (row, column) in &pairs {
                        perm[*row] = *column;
                    }
                    let mut row_full = Vec::with_capacity(rows + 1);
                    let mut col_full = Vec::with_capacity(columns + 1);
                    row_full.push(0.0);
                    col_full.push(0.0);
                    row_full.extend_from_slice(&self.row_duals);
                    col_full.extend_from_slice(&self.col_duals);
                    square::dense_scan_is_unique(&working, rows, &perm, &row_full, &col_full)
                } else {
                    let (rows_m, cols_m): (Vec<usize>, Vec<usize>) = pairs.into_iter().unzip();
                    rect::proves_bound(
                        &working,
                        &allowed,
                        rows,
                        columns,
                        &self.row_duals,
                        &self.col_duals,
                        &rows_m,
                        &cols_m,
                    )
                }
            }
        }
    }
}

/// Reusable buffers for a series of solves.
#[derive(Debug)]
pub struct AssignmentWork {
    engine: square::Engine,
    rect: rect::Scratch,
    costs: Vec<f64>,
    allowed: Vec<u8>,
    parked: Option<Certificate>,
    /// Winning permutation for the square matching path.
    chosen: Vec<usize>,
    /// Shortest-path permutation kept beside the walk.
    alternate: Vec<usize>,
}

impl AssignmentWork {
    /// Empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            engine: square::Engine::new(),
            rect: rect::Scratch::new(),
            costs: Vec::new(),
            allowed: Vec::new(),
            parked: None,
            chosen: Vec::new(),
            alternate: Vec::new(),
        }
    }

    /// Solve `costs` and return the assignment.
    ///
    /// # Errors
    ///
    /// See [`AssignmentError`].
    pub fn solve(
        &mut self,
        costs: &[f64],
        rows: usize,
        columns: usize,
        config: &AssignmentConfig,
    ) -> Result<Assignment, AssignmentError> {
        let mut out = Assignment {
            rows: Vec::new(),
            columns: Vec::new(),
            total: 0.0,
            unique: None,
            certificate: None,
            solver: Solver::ShortestPaths,
        };
        self.solve_into(costs, rows, columns, config, &mut out)?;
        Ok(out)
    }

    /// Write the assignment into `out`.
    ///
    /// On error, `out` is left unchanged.
    ///
    /// # Errors
    ///
    /// See [`AssignmentError`].
    pub fn solve_into(
        &mut self,
        costs: &[f64],
        rows: usize,
        columns: usize,
        config: &AssignmentConfig,
        out: &mut Assignment,
    ) -> Result<(), AssignmentError> {
        if self.fill_matching(costs, rows, columns, config, out)? {
            return Ok(());
        }
        let solved = solve_with(self, costs, rows, columns, config)?;
        write_assignment(out, solved, &mut self.parked);
        Ok(())
    }

    /// Detail::Matching on a square finite matrix, or an empty side.
    ///
    /// Returns `Ok(false)` when the rectangular solver has to run. `out` is
    /// untouched until the matching is known.
    fn fill_matching(
        &mut self,
        costs: &[f64],
        rows: usize,
        columns: usize,
        config: &AssignmentConfig,
        out: &mut Assignment,
    ) -> Result<bool, AssignmentError> {
        if !matches!(config.detail, Detail::Matching) {
            return Ok(false);
        }
        if rows.checked_mul(columns) != Some(costs.len()) {
            return Err(AssignmentError::Shape);
        }
        if rows == 0 || columns == 0 {
            let solver = reported_solver(config.solver, rows, columns);
            commit_matching(out, 0, &[], 0.0, solver, &mut self.parked);
            return Ok(true);
        }
        let mut forbidden = false;
        for (index, &cost) in costs.iter().enumerate() {
            if cost.is_finite() {
                continue;
            }
            if cost.is_nan() || config.non_finite == NonFinite::Reject {
                return Err(AssignmentError::NonFinite { index });
            }
            let positive = cost.is_sign_positive();
            let forbid = match config.objective {
                Objective::Minimize => positive,
                Objective::Maximize => !positive,
            };
            if !forbid {
                return Err(AssignmentError::NonFinite { index });
            }
            forbidden = true;
        }
        if rows != columns || forbidden {
            return Ok(false);
        }
        let use_paths = match config.solver {
            Solver::ShortestPaths => true,
            Solver::KuhnMunkres => false,
            Solver::Crossover { from } => rows >= from,
        };
        let n = rows;
        let kind = {
            let AssignmentWork {
                engine,
                costs: negated,
                chosen,
                alternate,
                ..
            } = self;
            write_square_perm(
                engine, negated, chosen, alternate, costs, n, config, use_paths,
            )?
        };
        let total = perm_total(costs, n, &self.chosen);
        let solver = match kind {
            SquareKind::Paths => Solver::ShortestPaths,
            SquareKind::Separated | SquareKind::Walked => Solver::KuhnMunkres,
        };
        commit_matching(out, n, &self.chosen, total, solver, &mut self.parked);
        Ok(true)
    }
}

fn write_assignment(
    out: &mut Assignment,
    mut solved: Assignment,
    parked: &mut Option<Certificate>,
) {
    out.rows.clear();
    out.rows.append(&mut solved.rows);
    out.columns.clear();
    out.columns.append(&mut solved.columns);
    out.total = solved.total;
    out.unique = solved.unique;
    out.solver = solved.solver;
    if let Some(src) = solved.certificate {
        let mut slot = out
            .certificate
            .take()
            .or_else(|| parked.take())
            .unwrap_or_else(Certificate::blank);
        slot.adopt(src);
        out.certificate = Some(slot);
    } else if let Some(existing) = out.certificate.take() {
        *parked = Some(existing);
    }
}

impl Default for AssignmentWork {
    fn default() -> Self {
        Self::new()
    }
}

/// Solve `costs` with `config`.
///
/// # Errors
///
/// See [`AssignmentError`].
///
/// ```
/// use rgsafemath_algo::assignment::{
///     minimum_cost_assignment, solve_assignment, AssignmentConfig, Objective,
/// };
///
/// let columns = minimum_cost_assignment(&[9.0, 1.0, 1.0, 9.0], 2).unwrap();
/// assert_eq!(columns, vec![1, 0]);
/// let max = solve_assignment(
///     &[9.0, 1.0, 1.0, 9.0],
///     2,
///     2,
///     &AssignmentConfig::default().with_objective(Objective::Maximize),
/// )
/// .unwrap();
/// assert_eq!(max.columns, vec![0, 1]);
/// assert_eq!(max.total, 18.0);
/// ```
pub fn solve_assignment(
    costs: &[f64],
    rows: usize,
    columns: usize,
    config: &AssignmentConfig,
) -> Result<Assignment, AssignmentError> {
    with_work(|work| work.solve(costs, rows, columns, config))
}

fn with_work<R>(body: impl FnOnce(&mut AssignmentWork) -> R) -> R {
    #[cfg(feature = "std")]
    {
        std::thread_local! {
            static WORK: std::cell::RefCell<AssignmentWork> =
                std::cell::RefCell::new(AssignmentWork::new());
        }
        WORK.with(|work| body(&mut work.borrow_mut()))
    }
    #[cfg(not(feature = "std"))]
    {
        body(&mut AssignmentWork::new())
    }
}

/// Column of each row under the default configuration.
///
/// `costs` has length `n * n`. The permutation is returned even when the matched sum is not finite.
///
/// # Errors
///
/// See [`AssignmentError`]. A non-square problem is not expressible here.
/// The call fails only when the matching itself cannot be built.
pub fn minimum_cost_assignment(costs: &[f64], n: usize) -> Result<Vec<usize>, AssignmentError> {
    with_work(|work| {
        if n.checked_mul(n) != Some(costs.len()) {
            return Err(AssignmentError::Shape);
        }
        if let Some(index) = costs.iter().position(|cost| !cost.is_finite()) {
            return Err(AssignmentError::NonFinite { index });
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let config = AssignmentConfig::default();
        let use_paths = n >= SHORTEST_PATH_FROM;
        let AssignmentWork {
            engine,
            costs: negated,
            chosen,
            alternate,
            ..
        } = work;
        write_square_perm(
            engine, negated, chosen, alternate, costs, n, &config, use_paths,
        )?;
        Ok(core::mem::take(chosen))
    })
}

struct Found {
    rows: Vec<usize>,
    columns: Vec<usize>,
    unique: bool,
    proved: bool,
    row_duals: Vec<f64>,
    col_duals: Vec<f64>,
    proof: Proof,
    solver: Solver,
}

fn reported_solver(solver: Solver, rows: usize, columns: usize) -> Solver {
    match solver {
        Solver::ShortestPaths => Solver::ShortestPaths,
        Solver::KuhnMunkres => Solver::KuhnMunkres,
        Solver::Crossover { from } => {
            if rows.min(columns) >= from {
                Solver::ShortestPaths
            } else {
                Solver::KuhnMunkres
            }
        }
    }
}

fn solve_with(
    work: &mut AssignmentWork,
    costs: &[f64],
    rows: usize,
    columns: usize,
    config: &AssignmentConfig,
) -> Result<Assignment, AssignmentError> {
    if rows.checked_mul(columns) != Some(costs.len()) {
        return Err(AssignmentError::Shape);
    }
    if rows == 0 || columns == 0 {
        // No dual vector is built. One side may be far past any allocation.
        let want_unique = !matches!(config.detail, Detail::Matching);
        return Ok(Assignment {
            rows: Vec::new(),
            columns: Vec::new(),
            total: 0.0,
            unique: want_unique.then_some(true),
            certificate: None,
            solver: reported_solver(config.solver, rows, columns),
        });
    }

    let mut forbidden = false;
    for (index, &cost) in costs.iter().enumerate() {
        if cost.is_finite() {
            continue;
        }
        if cost.is_nan() || config.non_finite == NonFinite::Reject {
            return Err(AssignmentError::NonFinite { index });
        }
        let positive = cost.is_sign_positive();
        let forbid = match config.objective {
            Objective::Minimize => positive,
            Objective::Maximize => !positive,
        };
        if !forbid {
            return Err(AssignmentError::NonFinite { index });
        }
        forbidden = true;
    }

    let square = rows == columns;
    if matches!(config.solver, Solver::KuhnMunkres) && (!square || forbidden) {
        return Err(AssignmentError::Unsupported);
    }

    let found = if square && !forbidden {
        let use_paths = match config.solver {
            Solver::ShortestPaths => true,
            Solver::KuhnMunkres => false,
            Solver::Crossover { from } => rows >= from,
        };
        square_solve(work, costs, rows, config, use_paths)?
    } else {
        rectangular_solve(work, costs, rows, columns, config)?
    };
    finish(costs, rows, columns, config, found)
}

enum SquareKind {
    Paths,
    Separated,
    Walked,
}

fn square_solve(
    work: &mut AssignmentWork,
    costs: &[f64],
    n: usize,
    config: &AssignmentConfig,
    use_paths: bool,
) -> Result<Found, AssignmentError> {
    let want_unique = !matches!(config.detail, Detail::Matching);
    let want_certificate = matches!(config.detail, Detail::Certificate);
    let kind = {
        let AssignmentWork {
            engine,
            costs: negated,
            chosen,
            alternate,
            ..
        } = work;
        write_square_perm(
            engine, negated, chosen, alternate, costs, n, config, use_paths,
        )?
    };
    let perm = work.chosen.clone();
    let walked_same = work.alternate == perm;
    let matrix: &[f64] = if config.objective == Objective::Minimize {
        costs
    } else {
        &work.costs
    };
    let engine = &work.engine;
    match kind {
        SquareKind::Paths => Ok(path_found(
            engine,
            matrix,
            n,
            &perm,
            want_unique,
            want_certificate,
        )),
        SquareKind::Separated => {
            // Separation already holds. Anneal still issues the certificate.
            // A false dense-scan flag is reported as unique at both details.
            let unique = want_unique;
            let (row_duals, col_duals) = if want_certificate {
                (engine.row_duals(n), engine.column_duals(n))
            } else {
                (Vec::new(), Vec::new())
            };
            Ok(Found {
                rows: (0..n).collect(),
                columns: perm,
                unique,
                proved: want_certificate,
                row_duals,
                col_duals,
                proof: Proof::KuhnMunkres,
                solver: Solver::KuhnMunkres,
            })
        }
        SquareKind::Walked => {
            let unique =
                walked_same && want_unique && square::noise_unique(engine, matrix, n, &perm);
            Ok(Found {
                rows: (0..n).collect(),
                columns: perm,
                unique,
                proved: false,
                row_duals: Vec::new(),
                col_duals: Vec::new(),
                proof: Proof::KuhnMunkres,
                solver: Solver::KuhnMunkres,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_square_perm(
    engine: &mut square::Engine,
    negated: &mut Vec<f64>,
    chosen: &mut Vec<usize>,
    alternate: &mut Vec<usize>,
    costs: &[f64],
    n: usize,
    config: &AssignmentConfig,
    use_paths: bool,
) -> Result<SquareKind, AssignmentError> {
    if config.objective == Objective::Maximize {
        negated.resize(costs.len(), 0.0);
        for (slot, &cost) in negated.iter_mut().zip(costs.iter()) {
            *slot = -cost;
        }
    }
    let matrix: &[f64] = if config.objective == Objective::Minimize {
        costs
    } else {
        negated
    };
    if use_paths {
        if !square::shortest_perm_into(engine, matrix, n, chosen) {
            return Err(AssignmentError::Overflow);
        }
        return Ok(SquareKind::Paths);
    }
    match square::shortest_km_into(engine, matrix, n, alternate) {
        Some(true) => {
            chosen.clear();
            chosen.extend_from_slice(alternate);
            Ok(SquareKind::Separated)
        }
        Some(false) => {
            if !square::kuhn_munkres_in(engine, matrix, n, chosen) {
                return match config.stall {
                    Stall::Refuse => Err(AssignmentError::Stalled),
                    Stall::Fallback => {
                        chosen.clear();
                        chosen.extend_from_slice(alternate);
                        Ok(SquareKind::Paths)
                    }
                };
            }
            if config.guard == Guard::Repair
                && guard::walk_is_worse(matrix, n, chosen, alternate, engine.km_peak())
            {
                chosen.clear();
                chosen.extend_from_slice(alternate);
                return Ok(SquareKind::Paths);
            }
            Ok(SquareKind::Walked)
        }
        None => {
            if !square::kuhn_munkres_in(engine, matrix, n, chosen) {
                return match config.stall {
                    Stall::Refuse => Err(AssignmentError::Stalled),
                    Stall::Fallback => Err(AssignmentError::Overflow),
                };
            }
            Ok(SquareKind::Walked)
        }
    }
}

fn path_found(
    engine: &square::Engine,
    matrix: &[f64],
    n: usize,
    perm: &[usize],
    want_unique: bool,
    want_certificate: bool,
) -> Found {
    let unique = want_unique && square::noise_unique(engine, matrix, n, perm);
    let mut row_duals = Vec::new();
    let mut col_duals = Vec::new();
    let mut proved = false;
    if want_certificate && unique {
        row_duals = engine.row_duals(n);
        col_duals = engine.column_duals(n);
        let mut row_full = Vec::with_capacity(n + 1);
        let mut col_full = Vec::with_capacity(n + 1);
        row_full.push(0.0);
        col_full.push(0.0);
        row_full.extend_from_slice(&row_duals);
        col_full.extend_from_slice(&col_duals);
        proved = square::dense_scan_is_unique(matrix, n, perm, &row_full, &col_full);
        if !proved {
            row_duals.clear();
            col_duals.clear();
        }
    }
    Found {
        rows: (0..n).collect(),
        columns: perm.to_vec(),
        unique,
        proved,
        row_duals,
        col_duals,
        proof: Proof::DenseScan,
        solver: Solver::ShortestPaths,
    }
}

fn rectangular_solve(
    work: &mut AssignmentWork,
    costs: &[f64],
    rows: usize,
    columns: usize,
    config: &AssignmentConfig,
) -> Result<Found, AssignmentError> {
    let n = costs.len();
    work.costs.resize(n, 0.0);
    work.allowed.resize(n, 1);
    for (index, &cost) in costs.iter().enumerate() {
        if cost.is_finite() {
            work.costs[index] = match config.objective {
                Objective::Minimize => cost,
                Objective::Maximize => -cost,
            };
            work.allowed[index] = 1;
        } else {
            work.costs[index] = 0.0;
            work.allowed[index] = 0;
        }
    }
    let prove = !matches!(config.detail, Detail::Matching);
    let AssignmentWork {
        rect,
        costs: working,
        allowed,
        ..
    } = work;
    let solved =
        rect::solve(rect, working, allowed, rows, columns, prove).map_err(|fail| match fail {
            rect::Fail::Infeasible => AssignmentError::Infeasible,
            rect::Fail::Overflow => AssignmentError::Overflow,
        })?;
    Ok(Found {
        rows: solved.rows,
        columns: solved.columns,
        unique: solved.unique,
        proved: solved.proved,
        row_duals: solved.row_duals,
        col_duals: solved.col_duals,
        proof: Proof::DenseScan,
        solver: Solver::ShortestPaths,
    })
}

fn finish(
    costs: &[f64],
    rows: usize,
    columns: usize,
    config: &AssignmentConfig,
    found: Found,
) -> Result<Assignment, AssignmentError> {
    let total = matched_total(costs, columns, &found.rows, &found.columns);
    let want_unique = !matches!(config.detail, Detail::Matching);
    let want_certificate = matches!(config.detail, Detail::Certificate);
    let Found {
        rows: matched_rows,
        columns: matched_cols,
        unique,
        proved,
        row_duals,
        col_duals,
        proof,
        solver,
    } = found;
    let certificate = (want_certificate && proved).then_some(Certificate {
        row_duals,
        col_duals,
        rows,
        cols: columns,
        objective: config.objective,
        non_finite: config.non_finite,
        solver,
        proof,
    });
    Ok(Assignment {
        rows: matched_rows,
        columns: matched_cols,
        total,
        unique: want_unique.then_some(unique),
        certificate,
        solver,
    })
}

fn commit_matching(
    out: &mut Assignment,
    n: usize,
    perm: &[usize],
    total: f64,
    solver: Solver,
    parked: &mut Option<Certificate>,
) {
    out.rows.clear();
    if out.rows.capacity() < n {
        out.rows.reserve(n - out.rows.capacity());
    }
    for row in 0..n {
        out.rows.push(row);
    }
    out.columns.clear();
    out.columns.extend_from_slice(perm);
    out.total = total;
    out.unique = None;
    out.solver = solver;
    if let Some(existing) = out.certificate.take() {
        *parked = Some(existing);
    }
}

fn perm_total(costs: &[f64], n: usize, perm: &[usize]) -> f64 {
    let mut total = 0.0;
    for (row, &column) in perm.iter().enumerate() {
        total += costs[row * n + column];
    }
    total
}

fn matched_total(costs: &[f64], columns: usize, rows: &[usize], matched: &[usize]) -> f64 {
    let mut total = 0.0;
    for (&row, &column) in rows.iter().zip(matched.iter()) {
        total += costs[row * columns + column];
    }
    total
}

fn working_costs(
    costs: &[f64],
    objective: Objective,
    non_finite: NonFinite,
) -> Option<(Vec<f64>, Vec<u8>)> {
    let mut working = vec![0.0; costs.len()];
    let mut allowed = vec![1u8; costs.len()];
    for (index, &cost) in costs.iter().enumerate() {
        if cost.is_finite() {
            working[index] = match objective {
                Objective::Minimize => cost,
                Objective::Maximize => -cost,
            };
            continue;
        }
        if cost.is_nan() || non_finite == NonFinite::Reject {
            return None;
        }
        let positive = cost.is_sign_positive();
        let forbid = match objective {
            Objective::Minimize => positive,
            Objective::Maximize => !positive,
        };
        if !forbid {
            return None;
        }
        allowed[index] = 0;
    }
    Some((working, allowed))
}

fn ordered_pairs(
    rows: &[usize],
    columns: &[usize],
    n_rows: usize,
    n_cols: usize,
) -> Option<Vec<(usize, usize)>> {
    if rows.len() != columns.len() {
        return None;
    }
    let mut pairs: Vec<(usize, usize)> =
        rows.iter().copied().zip(columns.iter().copied()).collect();
    pairs.sort_unstable();
    let mut seen_row = vec![false; n_rows];
    let mut seen_col = vec![false; n_cols];
    for &(row, column) in &pairs {
        if row >= n_rows || column >= n_cols || seen_row[row] || seen_col[column] {
            return None;
        }
        seen_row[row] = true;
        seen_col[column] = true;
    }
    Some(pairs)
}

fn pairs_allowed(allowed: &[u8], columns: usize, pairs: &[(usize, usize)]) -> bool {
    pairs
        .iter()
        .all(|&(row, column)| allowed[row * columns + column] != 0)
}

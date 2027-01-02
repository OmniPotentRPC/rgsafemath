# Assignment and the Horn spectrum

`rgsafemath-algo` solves the dense linear assignment problem. The cost buffer is row-major, with `rows` rows and `columns` columns. The solver matches `min(rows, columns)` pairs. `rgsafemath_core::frameops` also returns the full Horn spectrum of a 3 by 3 covariance. The calls below use the signatures of this release. records the square permutations, ties included. `Guard::Preserve` returns those permutations. sums a Wasserstein-1 distance inside each atom type, which is this matching.

## Add the crate

Depend on `rgsafemath-algo` at the same version as `rgsafemath-core`. The crate license is MIT, and the crate requires Rust 1.89. The default feature `std` is on. A target that has `alloc` and no `std` turns the default features off. The same functions build for `wasm32-unknown-unknown` and for 64-bit Arm. The crate root stays general. The solver is `rgsafemath_algo::assignment`.

## Match a square matrix

``` rust
use rgsafemath_algo::assignment::minimum_cost_assignment;
use rgsafemath_algo::assignment::solve_assignment;
use rgsafemath_algo::assignment::AssignmentConfig;
use rgsafemath_algo::assignment::AssignmentError;
use rgsafemath_algo::assignment::Detail;

fn match_two() -> Result<(), AssignmentError> {
    let costs = [4.0, 1.0, 3.0, 2.0];
    let columns = minimum_cost_assignment(&costs, 2)?;
    assert_eq!(columns, vec![1, 0]);
    let config = AssignmentConfig::default().with_detail(Detail::Certificate);
    let found = solve_assignment(&costs, 2, 2, &config)?;
    assert_eq!(found.rows, vec![0, 1]);
    assert_eq!(found.columns, vec![1, 0]);
    assert_eq!(found.total, 4.0);
    assert_eq!(found.unique, Some(true));
    let proof = found.certificate.expect("the stored duals prove the matching");
    assert!(proof.certifies(&costs, 2, 2, &found.rows, &found.columns));
    Ok(())
}
```

`minimum_cost_assignment` uses the default configuration. It returns the column of each row. Row 0 takes column 1 and row 1 takes column 0. That matching is the unique minimum, and its total is 4.

## Read `Assignment`

`rows` lists the matched rows in ascending order. `columns[i]` is the column matched to `rows[i]`. `total` is the sum of those entries of the input, with the sign of the input. An empty side returns no pairs and a total of 0, under every solver. The other side may be any length. The call does not allocate storage for that side. A certificate is omitted; its duals would store one entry per row and per column. `unique` is `None` when the detail is `Matching`. `certificate` is present when the detail is `Certificate` and the stored duals certify the matching. A true `unique` flag can leave `certificate` empty. `solver` is `KuhnMunkres` or `ShortestPaths`. It names the method whose tie break produced the pairs. The vector kernel and the scalar kernel return the same permutation.

## Choose the objective, the solver, and the detail

`AssignmentConfig` is `Copy`, and its fields are public. `Default` fills the table below. `with_objective`, `with_solver`, `with_detail`, `with_non_finite`, `with_stall`, and `with_guard` each return a new configuration.

| Field        | Default                  |
|--------------|--------------------------|
| `objective`  | `Minimize`               |
| `solver`     | `Crossover { from: 98 }` |
| `detail`     | `Matching`               |
| `non_finite` | `Reject`                 |
| `stall`      | `Fallback`               |
| `guard`      | `Repair`                 |

`SHORTEST_PATH_FROM` is 98. `Crossover { from: 98 }` uses Kuhn-Munkres below 98 and shortest paths from 98 up. `Solver::ShortestPaths` uses shortest paths at every order. `Solver::KuhnMunkres` uses Kuhn-Munkres on a square matrix with no forbidden pair. On square finite input, `Minimize` with `Crossover { from: 98 }` and `Guard::Preserve` returns the permutation of , on both sides of 98 and at every detail. The default `Guard::Repair` keeps that permutation unless the walk costs more than successive shortest paths by more than the repair slack. `ShortestPaths` returns the successive-shortest-paths permutation of that reference at every order. `KuhnMunkres` with `Guard::Preserve` returns the permutation that reference returns below 98. `Objective::Maximize` maximizes the total. Negating a finite cost is exact. On a square finite matrix the configured solver runs on those negated costs. `Solver::KuhnMunkres` stays Kuhn-Munkres. `Detail::Matching` returns the pairs and the total. `Detail::Uniqueness` also sets `unique`. `Detail::Certificate` also returns duals when those duals certify the matching. Each level includes the one before it.

## Rectangular costs and forbidden pairs

`Crossover` and `ShortestPaths` solve a rectangular matrix by shortest paths. `KuhnMunkres` on a non-square matrix returns `AssignmentError::Unsupported`. `NonFinite::Reject` refuses every NaN and every infinity. The error is `NonFinite { index }`, and `index` is the row-major position. `NonFinite::Forbid` treats `+inf` as a forbidden pair under `Minimize`, and `-inf` as a forbidden pair under `Maximize`. A NaN, and the infinity of the opposite sign, still return `NonFinite`. `Crossover` sends a matrix that contains a forbidden pair to shortest paths. `KuhnMunkres` with a forbidden pair returns `Unsupported`. When no matching of `min(rows, columns)` allowed pairs exists, the error is `Infeasible`.

## Uniqueness

The solver computes uniqueness at every order and every shape when the detail asks for it. No other matching has the same total within the slack below. On a rectangular matrix, a move onto a free column counts. On a square matrix with `Solver::ShortestPaths`, the flag matches the uniqueness test of . Let `s` be the maximum of 1 and the largest absolute cost. On the shortest-path path the slack is `1e-8 * (1 + s)`. An alternating cycle whose reduced costs stay inside that slack is the same optimum. On the Kuhn-Munkres path, with `n` the order, the slack is `2 * n * (s * 1e-9 + 2 * noise)`. Here `noise` is the larger of the absolute reduced cost of each matched edge and the negative reduced cost of each unmatched edge. Kuhn-Munkres treats an edge as tight when the absolute reduced cost is at most `1e-9 * s` . Shortest paths replace a stored candidate only when the new reduced cost is strictly smaller, so an equal reduced cost keeps the earlier column . The default path below 98 is `Guard::Repair`. It keeps the walk unless that matching costs more than successive shortest paths by more than the repair slack. The slack is `n * 1e-9 * magnitude + 8 n ε * magnitude`. `magnitude` is the largest absolute cost that remains after a tier more than `1e11` above both 1 and the next lower tier is left out. Magnitudes within a factor of `1e6` are one tier. The floor of 1 is not used. The excess sums `left - right` on the rows whose columns differ. When the largest magnitude is at most `1e11`, that magnitude is the scale and the excess is the plain sum of those differences. Above that, the excess is the exact sum of the walk entries and the negated shortest-path entries, and the scale is the full remaining magnitude. An exact sum past the largest finite value is infinite. It exceeds any finite slack. `Guard::Preserve` returns the unguarded walk. A gap near `1e-12` on costs near 1 stays with the walk, including `[[1, 1 + 1e-12], [1 + 1e-12, 1]]`. The bundled test that puts `1e-12` off a zero diagonal is repaired. One `1e100`, `1e12`, or `1e15` among small integers is repaired. A matrix with half of its entries equal to `1e100` is repaired. `Preserve` is the setting for a bit-for-bit walk. A rectangular or forbidden scan scales by a power of two only far enough that sums of the largest entries stay finite. An entry far below the rounding of the largest may flush to zero. That flush is not an error. Shortest-path optimality remains valid up to rounding relative to the largest magnitude. When every perfect matching must use entries near `1e308`, shortest paths can miss a better finite part. One such matrix is `[[1, 1e308, 1e308], [2, 1e308, 1e308], [0, 1e308, 1e308]]`. Repair keeps the walk there. `Overflow` means the solve's own arithmetic left binary64. A matching whose sum is not a finite binary64 number is still returned, and `total` is that sum. `minimum_cost_assignment` returns the permutation in that case. Rectangular assignment follows .

## Certificate

`Detail::Certificate` returns a `Certificate` when the stored duals certify the matching. That certificate can be absent while `unique` is true. On the Kuhn-Munkres path the certificate uses the separation of at every order, and `certifies` adds nothing stricter. Where that separation applies, `unique` is true even when the dense-scan flag is false, and the certificate is still issued. Both details report that flag. A nearby matrix can reuse those duals. A shortest-path certificate lower-bounds every other matching from the stored duals, including a free column or a free row. The bound adds the uniqueness slack on top of the measured residual and the reduced-cost rounding. The check accepts in one pass when every unmatched reduced cost clears the margin, and it searches the other edges only otherwise. An edge equal to the margin stays inside that search. On a square matrix of finite costs, when the default path below 98 keeps the walk, presence and `certifies` follow . A rectangular matrix and a forbidden pair use shortest paths on that path. When `Guard::Repair` replaces the walk, the certificate is the shortest-path check. `row_duals` has one value per row, in the caller's row order. `column_duals` has one value per column. Both are in the units of the input costs, including after a power-of-two scaling. Under `Objective::Maximize` these are the duals of the negated costs. `transposed` swaps the two orientations. `certifies` decides from the duals. It does not solve the matrix again. The check is sound for the configuration that produced the certificate. Pass the perturbed matrix, or the transposed costs, to `certifies` when the matching is reused.

## Reuse scratch

`AssignmentWork::new` allocates the scratch of one solve. `solve` and `solve_into` reuse it across later calls. `solve_into` writes into a caller-owned `Assignment`. `solve_assignment` reuses one scratch on the calling thread. That reuse is on when `std` is enabled. `AssignmentWork` is the scratch a caller owns. Calls on separate `AssignmentWork` values do not change one another's results. One shared `AssignmentWork` serves one caller at a time.

## Errors

A length other than `rows * columns`, or a product `rows * columns` that overflows, is `Shape`.

- `Shape` means the buffer and the dimensions disagree, or the product overflows.
- `NonFinite { index }` means the policy rejects the entry at that row-major index.
- `Unsupported` means Kuhn-Munkres was asked for a non-square matrix or a forbidden pair.
- `Infeasible` means no matching of `min(rows, columns)` allowed pairs exists.
- `Stalled` means `Stall::Refuse` and the Kuhn-Munkres walk stopped before a matching.
- `Overflow` means the solve's own arithmetic left binary64. A matched sum that is not finite is returned with the matching. A cost of 1e-30 beside 10 stays a finite solve.

`Stall::Fallback` solves the stalled Kuhn-Munkres case by shortest paths and reports `ShortestPaths` when that scan returns a matching. When the scan also stops, the error is `Overflow`. A permutation that Kuhn-Munkres returns is unchanged. `Stall::Refuse` returns `Stalled`. Every path returns a matching or one of these errors.

## Call C and Python

The C entry is `rgsafemath_solve_assignment` in `include/rgsafemath.h`. The caller owns every buffer. The call covers the shape, the objective, the solver, the detail, forbidden pairs, the stall policy, the total, uniqueness, and the duals. The status codes are the existing `RGSAFEMATH_*` values.

| Rust error    | C status                       |
|---------------|--------------------------------|
| `Shape`       | `RGSAFEMATH_ERR_SHAPE`         |
| `NonFinite`   | `RGSAFEMATH_ERR_INVALID_ARG`   |
| `Unsupported` | `RGSAFEMATH_ERR_INVALID_ARG`   |
| `Infeasible`  | `RGSAFEMATH_ERR_PIVOT`         |
| `Stalled`     | `RGSAFEMATH_ERR_NOT_CONVERGED` |
| `Overflow`    | `RGSAFEMATH_ERR_RANGE`         |

A null pointer, an unknown enumerator, or buffers that overlap is also `RGSAFEMATH_ERR_INVALID_ARG`. `non_finite_index` receives the row-major index of a refused entry. `unique` receives -1 when uniqueness was not requested, and otherwise 0 or 1. `solver_used` receives 1 for Kuhn-Munkres and 2 for shortest paths. A null configuration selects the defaults. A zero-initialized configuration does too. `crossover_from` of 0 means 98. `stall` of 0 falls back to shortest paths, and 1 refuses. `guard` of 0 repairs, and 1 preserves the walk. A panic inside `rgsafemath_solve_assignment` aborts the process and does not cross the boundary. Python 3.10 exports `solve_assignment`. `costs` is a two-dimensional array, and its shape supplies the dimensions. A one-dimensional array, a three-dimensional array, or a scalar raises `ValueError`, and the message names `costs`. `objective` is `"minimize"` or `"maximize"`, and the default is minimize. `solver` is `"crossover"`, `"kuhn_munkres"`, or `"shortest_paths"`. `crossover_from` is the order where crossover switches, and the default is 98. The value is read when `solver` is `"crossover"`. `detail` is `"matching"`, `"uniqueness"`, or `"certificate"`. `non_finite` is `"reject"` or `"forbid"`. `stall` is `"refuse"` or `"fallback"`. `guard` is `"repair"` or `"preserve"`, and the default is `"repair"`. The result is a dictionary with `rows`, `columns`, `total`, `unique`, `solver`, `row_duals`, and `column_duals`. `unique` is `None` when the detail is matching. `solver` is `"kuhn_munkres"` or `"shortest_paths"`. `row_duals` and `column_duals` are lists when a certificate exists, and `None` otherwise. A true `unique` flag can still leave both `None`. For a maximum, those duals are the duals of the negated costs. `Overflow` raises `OverflowError`. The other errors raise `ValueError`.

``` python
import rgsafemath as sm

costs = [[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]]
found = sm.solve_assignment(costs, detail="certificate")
assert found["columns"] == [1, 0, 2]
assert found["total"] == 5.0
assert found["unique"] is True
```

## Ask for the Horn spectrum

`frame_horn_spectrum`, `FrameSpectrum`, `frame_quaternion_rotation`, and `frame_symmetric_eigen` live in `rgsafemath_core::frameops`. They have no C entry and no Python entry. The order, the sign of each vector, and the NaN rule are in .

``` rust
use rgsafemath_core::frameops::frame_horn_spectrum;
use rgsafemath_core::frameops::frame_quaternion_rotation;
use rgsafemath_core::frameops::frame_symmetric_eigen;

let zero = [[0.0; 3]; 3];
let spectrum = frame_horn_spectrum(&zero);
assert_eq!(spectrum.values, [0.0, 0.0, 0.0, 0.0]);
let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
assert_eq!(spectrum.rotation(0), identity);
let _same = frame_quaternion_rotation(spectrum.vectors[0]);
let block = [[0.0; 4]; 4];
let _leading = frame_symmetric_eigen(&block, 2);
```

`rotation(k)` is the row-form matrix of quaternion `k`, the same form as `FrameAlign::rotation`. A row `r` becomes `r R`. The stored quaternion equals the right-handed quaternion of the inverse rotation, from `a_i` onto `b_i`. The Horn spectrum section of states the convention. `k` above 3 returns a matrix of NaN. `signed_singular_values` returns three numbers `s0`, `s1`, and `s2` with `s0` at least `s1` and `s1` at least `s2`. `s2` is negative when the determinant of `H` is negative. The eigenvalue of each quaternion is `trace(H R)`, in the units of `H`. builds that symmetric matrix. is the rotation that brings the rows `b_i R` onto the rows `a_i`. is the characteristic polynomial of the same matrix. `frame_symmetric_eigen` uses cyclic Jacobi and the relative stopping rule of . A subnormal block is scaled up by a power of two before those sweeps.

#!/usr/bin/env python3
"""Call every public rgsafemath entry and print hex results.

``hardware_topology`` and ``dispatcher_stats`` are included and marked
platform facts. A later comparison ignores those two objects.
"""

from __future__ import annotations

import json

import numpy as np

import rgsafemath as sm

PLATFORM = {"hardware_topology", "dispatcher_stats"}


def pack(value):
    if isinstance(value, dict):
        return {str(key): pack(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        flat = np.ascontiguousarray(value)
        if np.issubdtype(flat.dtype, np.floating):
            return [float(item).hex() for item in flat.reshape(-1)]
        if np.issubdtype(flat.dtype, np.integer):
            return [int(item) for item in flat.reshape(-1)]
        return [pack(item) for item in flat.reshape(-1)]
    if isinstance(value, list | tuple):
        return [pack(item) for item in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, np.floating | float):
        return float(value).hex()
    if isinstance(value, np.integer | int):
        return int(value)
    if isinstance(value, bytes | bytearray):
        return value.hex()
    if isinstance(value, str):
        return value
    if value is None:
        return None
    raise TypeError(f"cannot pack {type(value)!r}")


def calls() -> dict:
    x = np.array([1.0e16, 1.0, -1.0e16, 0.5], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0, 0.25], dtype=np.float64)
    a = np.array([[2.0, 0.5], [0.5, 2.0]], dtype=np.float64)
    b = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    eye = np.eye(2, dtype=np.float64)
    vec = np.array([0.25, -0.5], dtype=np.float64)
    limbs = np.array([[0, 0x4000000000000000], [0, 0x4000000000000000]], dtype=np.uint64)
    bits = np.array([0x3F80, 0x4000], dtype=np.uint16)
    half = np.array([1.0, 2.0], dtype=np.float16)
    indptr = np.array([0, 2, 4], dtype=np.uintp)
    indices = np.array([0, 1, 0, 1], dtype=np.uintp)
    data = np.array([1.0e16, 1.0, 2.0, 3.0], dtype=np.float64)
    csr_x = np.array([[1.0], [-1.0e16]], dtype=np.float64)
    csr_b = np.array([[0.0], [-3.0e16]], dtype=np.float64)
    rows = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.uint16)
    ordered = sm.OrderedF64(1, 2, "sum")
    ordered.push(0, 1.0)
    ordered.push(1, 0.5)
    wire = ordered.to_wire()
    k_mat = np.array([[2.0, 0.1], [0.1, 2.0]])
    noise = np.array([0.2, 0.2])
    b_mat = np.eye(2)
    x_mat = np.linalg.solve(k_mat, b_mat)
    # m_rhs is 2, so the starred diagonal has length 1.
    k_star = np.array([1.0])
    chol = np.linalg.cholesky(k_mat)
    return {
        "__version__": lambda: sm.__version__,
        "OrderedF64": lambda: sm.OrderedF64.from_wire(wire).finish(),
        "verify_no_fp_contraction": sm.verify_no_fp_contraction,
        "unit_roundoff": sm.unit_roundoff,
        "exact_fma": lambda: sm.exact_fma(1.0e16, 1.0, -1.0e16),
        "sum2": lambda: sm.sum2(x),
        "mean2": lambda: sm.mean2(x),
        "mean2_by": lambda: sm.mean2_by(x, 3.0),
        "sum2_rows": lambda: sm.sum2_rows(a),
        "mean2_rows": lambda: sm.mean2_rows(a),
        "sum_k": lambda: sm.sum_k(x, 3),
        "dot2": lambda: sm.dot2(x, y),
        "dot2_tuned": lambda: sm.dot2_tuned(x, y),
        "dot2_tuned_floor": lambda: sm.dot2_tuned_floor(x, y),
        "dot2_rows": lambda: sm.dot2_rows(a, b),
        "repro_dot_rows": lambda: sm.repro_dot_rows(a, b),
        "repro_dot_rows_broadcast": lambda: sm.repro_dot_rows_broadcast(a, vec),
        "dot2_dekker": lambda: sm.dot2_dekker(x, y),
        "dot_k": lambda: sm.dot_k(x, y, 3),
        "exact_sum": lambda: sm.exact_sum(x),
        "exact_dot": lambda: sm.exact_dot(x, y),
        "exact_dot3": lambda: sm.exact_dot3(x, y, y),
        "gemv_dot2": lambda: sm.gemv_dot2(a, vec),
        "gemm_dot2": lambda: sm.gemm_dot2(a, b),
        "gemm_exact_residual": lambda: sm.gemm_exact_residual(a, b, a @ b),
        "hardware_topology": sm.hardware_topology,
        "dispatcher_stats": sm.dispatcher_stats,
        "dispatcher_reset": lambda: sm.dispatcher_reset() or "reset",
        "dispatcher_set_policy": lambda: sm.dispatcher_set_policy("analytical", 0.25) or "set",
        "exact_gemm": lambda: sm.exact_gemm(a, b, "bounded_limbs"),
        "centered_crt_gemm_i64": lambda: sm.centered_crt_gemm_i64(
            np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]]), "zero"
        ),
        "goal_cert_gp_posterior": lambda: sm.goal_cert_gp_posterior(
            k_mat, b_mat, x_mat, noise, k_star
        ),
        "goal_cert_unfinished_queries": lambda: sm.goal_cert_unfinished_queries(
            k_mat, b_mat, x_mat, noise, k_star, 1.0e-6, 1.0e-6
        ),
        "goal_cert_pcg_refine": lambda: sm.goal_cert_pcg_refine(
            k_mat, noise, chol, b_mat, k_star, 1.0e-6, 1.0e-6, 2
        ),
        "ozaki2_dot": lambda: sm.ozaki2_dot(x, y, False),
        "ozaki2_gemm": lambda: sm.ozaki2_gemm(a, b, False),
        "plan_ozaki_fp8_slices": lambda: sm.plan_ozaki_fp8_slices(1.0e-12, 64),
        "ozaki_fp8_e4m3_gemm": lambda: sm.ozaki_fp8_e4m3_gemm(a, b, 14, False),
        "ozaki_fp8_e5m2_gemm": lambda: sm.ozaki_fp8_e5m2_gemm(a, b, 18, False),
        "gram_upper_u64": lambda: sm.gram_upper_u64(rows),
        "gram_upper_f64_simd": lambda: sm.gram_upper_f64_simd(rows),
        "gram_upper_ozaki_ii": lambda: sm.gram_upper_ozaki_ii(rows),
        "csr_dot2_residual": lambda: sm.csr_dot2_residual(indptr, indices, data, csr_x, csr_b),
        "ln_certified": lambda: sm.ln_certified(2.0),
        "ln_fast": lambda: sm.ln_fast(2.0),
        "log2_certified": lambda: sm.log2_certified(2.0),
        "log10_certified": lambda: sm.log10_certified(10.0),
        "binary128_add": lambda: sm.binary128_add(limbs, limbs),
        "binary128_sum": lambda: sm.binary128_sum(limbs),
        "binary128_dot": lambda: sm.binary128_dot(limbs, limbs),
        "binary128_gemm_ozaki2": lambda: sm.binary128_gemm_ozaki2(
            limbs.reshape(1, 2, 2), limbs.reshape(2, 1, 2)
        ),
        "binary128_parse": lambda: sm.binary128_parse("0.1"),
        "binary128_from_f64": lambda: sm.binary128_from_f64(2.0),
        "binary128_format": lambda: sm.binary128_format(0, 0x4000000000000000),
        "ln1p_certified": lambda: sm.ln1p_certified(1.0e-8),
        "exp_certified": lambda: sm.exp_certified(1.0),
        "expm1_certified": lambda: sm.expm1_certified(1.0e-8),
        "atan_certified": lambda: sm.atan_certified(1.0),
        "half_minus_atan_over_pi": lambda: sm.half_minus_atan_over_pi(1.0e6),
        "one_minus_sum": lambda: sm.one_minus_sum([0.5, 0.25]),
        "erfcx_certified": lambda: sm.erfcx_certified(0.0),
        "erfcx_deriv_certified": lambda: sm.erfcx_deriv_certified(0.0),
        "erfc_certified": lambda: sm.erfc_certified(0.0),
        "erf_certified": lambda: sm.erf_certified(0.0),
        "lambert_w0_certified": lambda: sm.lambert_w0_certified(0.5),
        "lambert_wm1_certified": lambda: sm.lambert_wm1_certified(-0.1),
        "phi1_certified": lambda: sm.phi1_certified(0.3),
        "phi2_certified": lambda: sm.phi2_certified(0.3),
        "sinpi_certified": lambda: sm.sinpi_certified(0.5),
        "cospi_certified": lambda: sm.cospi_certified(0.5),
        "log_add_exp_certified": lambda: sm.log_add_exp_certified(1.0, 2.0),
        "log_sum_exp_certified": lambda: sm.log_sum_exp_certified(x),
        "log_sum_exp_rows": lambda: sm.log_sum_exp_rows(a),
        "log_softmax_rows": lambda: sm.log_softmax_rows(a),
        "repro_sum": lambda: sm.repro_sum(x),
        "repro_dot": lambda: sm.repro_dot(x, y),
        "sum_f16": lambda: sm.sum_f16(half),
        "sum_bf16": lambda: sm.sum_bf16(bits),
        "repro_sum_f16": lambda: sm.repro_sum_f16(half),
        "repro_sum_bf16": lambda: sm.repro_sum_bf16(bits),
        "dot_f16": lambda: sm.dot_f16(half, half),
        "dot_bf16": lambda: sm.dot_bf16(bits, bits),
        "gemm_f16": lambda: sm.gemm_f16(half.reshape(2, 1), half.reshape(1, 2)),
        "gemm_bf16": lambda: sm.gemm_bf16(bits.reshape(2, 1), bits.reshape(1, 2)),
        "dlpack_sum2": lambda: sm.dlpack_sum2(x),
        "dlpack_repro_sum": lambda: sm.dlpack_repro_sum(x),
        "dlpack_dot2": lambda: sm.dlpack_dot2(x, y),
        "dlpack_repro_dot": lambda: sm.dlpack_repro_dot(x, y),
        "exp_certified_slice": lambda: sm.exp_certified_slice(vec),
        "expm1_certified_slice": lambda: sm.expm1_certified_slice(vec),
        "expm1_certified_slice_parallel": lambda: sm.expm1_certified_slice_parallel(vec),
        "ln_certified_slice": lambda: sm.ln_certified_slice(np.abs(vec)),
        "ln_fast_slice": lambda: sm.ln_fast_slice(np.abs(vec)),
        "ln1p_certified_slice": lambda: sm.ln1p_certified_slice(vec),
        "ln1p_certified_slice_parallel": lambda: sm.ln1p_certified_slice_parallel(vec),
        "atan_certified_slice": lambda: sm.atan_certified_slice(vec),
        "atan_certified_slice_parallel": lambda: sm.atan_certified_slice_parallel(vec),
        "atan2_certified_slice": lambda: sm.atan2_certified_slice(vec, vec),
        "atan2_certified_slice_parallel": lambda: sm.atan2_certified_slice_parallel(vec, vec),
        "asin_certified_slice": lambda: sm.asin_certified_slice(vec),
        "asin_certified_slice_parallel": lambda: sm.asin_certified_slice_parallel(vec),
        "acos_certified_slice": lambda: sm.acos_certified_slice(vec),
        "acos_certified_slice_parallel": lambda: sm.acos_certified_slice_parallel(vec),
        "erf_certified_slice": lambda: sm.erf_certified_slice(vec),
        "erf_certified_slice_parallel": lambda: sm.erf_certified_slice_parallel(vec),
        "erfc_certified_slice": lambda: sm.erfc_certified_slice(vec),
        "erfc_certified_slice_parallel": lambda: sm.erfc_certified_slice_parallel(vec),
        "erfcx_certified_slice": lambda: sm.erfcx_certified_slice(vec),
        "erfcx_deriv_certified_slice": lambda: sm.erfcx_deriv_certified_slice(vec),
        "erfcx_deriv_slice": lambda: sm.erfcx_deriv_slice(vec, sm.erfcx_certified_slice(vec)),
        "phi1_certified_slice": lambda: sm.phi1_certified_slice(vec),
        "phi2_certified_slice": lambda: sm.phi2_certified_slice(vec),
        "sinpi_certified_slice": lambda: sm.sinpi_certified_slice(vec),
        "cospi_certified_slice": lambda: sm.cospi_certified_slice(vec),
        "sincospi_certified": lambda: sm.sincospi_certified(0.25),
        "sincospi_certified_slice": lambda: sm.sincospi_certified_slice(vec),
        "sin_certified": lambda: sm.sin_certified(1.0e22),
        "cos_certified": lambda: sm.cos_certified(1.0e22),
        "tan_certified": lambda: sm.tan_certified(1.0),
        "sinh_certified": lambda: sm.sinh_certified(0.5),
        "cosh_certified": lambda: sm.cosh_certified(0.5),
        "tanh_certified": lambda: sm.tanh_certified(0.5),
        "asinh_certified": lambda: sm.asinh_certified(0.5),
        "acosh_certified": lambda: sm.acosh_certified(1.5),
        "atanh_certified": lambda: sm.atanh_certified(0.5),
        "cbrt_certified": lambda: sm.cbrt_certified(-2.0),
        "pow_certified": lambda: sm.pow_certified(2.0, 0.5),
        "hypot_certified": lambda: sm.hypot_certified(1.0, 2.0),
        "sincos_certified": lambda: sm.sincos_certified(1.0),
        "sinhcosh_certified": lambda: sm.sinhcosh_certified(0.5),
        "sin_certified_slice": lambda: sm.sin_certified_slice(vec),
        "cos_certified_slice": lambda: sm.cos_certified_slice(vec),
        "sincos_certified_slice": lambda: sm.sincos_certified_slice(vec),
        "sinh_certified_slice": lambda: sm.sinh_certified_slice(vec),
        "cosh_certified_slice": lambda: sm.cosh_certified_slice(vec),
        "sinhcosh_certified_slice": lambda: sm.sinhcosh_certified_slice(vec),
        "tanh_certified_slice": lambda: sm.tanh_certified_slice(vec),
        "sinhc_pair_certified": lambda: sm.sinhc_pair_certified(0.5),
        "ldexp_f64": lambda: sm.ldexp_f64(1.5, -3),
        "atan2_certified": lambda: sm.atan2_certified(1.0, 1.0),
        "asin_certified": lambda: sm.asin_certified(0.5),
        "acos_certified": lambda: sm.acos_certified(0.5),
        "blue_norm2": lambda: sm.blue_norm2(vec),
        "blue_norm2_tuned": lambda: sm.blue_norm2_tuned(vec),
        "blue_norm2_rows": lambda: sm.blue_norm2_rows(a),
        "l1_distance_certified": lambda: sm.l1_distance_certified(x, y),
        "lp_norm_certified": lambda: sm.lp_norm_certified(y, 3.0),
        "lp_distance_certified": lambda: sm.lp_distance_certified(x, y, 3.0),
        "sin_deg_certified": lambda: sm.sin_deg_certified(30.0),
        "cos_deg_certified": lambda: sm.cos_deg_certified(120.0),
        "sincos_deg_certified": lambda: sm.sincos_deg_certified(90.0),
        "erf_diff_certified": lambda: sm.erf_diff_certified(3.0, 3.0),
        "ewald_split_lambda_certified": lambda: sm.ewald_split_lambda_certified(1.0, 0.0, 0.0),
        "angle_rad": lambda: sm.angle_rad(vec, y[:2]),
        "acute_angle_rad": lambda: sm.acute_angle_rad(vec, y[:2]),
        "subspace_angles_rad": lambda: sm.subspace_angles_rad(eye, eye),
        "log1mexp": lambda: sm.log1mexp(1.0),
        "log1mexp_slice": lambda: sm.log1mexp_slice(y),
        "log_sigmoid_slice": lambda: sm.log_sigmoid_slice(x),
        "sigmoid_slice": lambda: sm.sigmoid_slice(x),
        "log_sinh_positive": lambda: sm.log_sinh_positive(1.0),
        "asinc_certified": lambda: sm.asinc_certified(0.5),
        "asinc_deriv_certified": lambda: sm.asinc_deriv_certified(0.5),
        "fast_acc_sum": lambda: sm.fast_acc_sum(x),
        "exact_sum_sign": lambda: sm.exact_sum_sign(x),
        "fab_sum": lambda: sm.fab_sum(x, 2),
        "welford_stats": lambda: sm.welford_stats(x),
        "weighted_welford_stats": lambda: sm.weighted_welford_stats(x, [1.0, 2.0, 1.0, 2.0]),
        "chan_merge": lambda: sm.chan_merge(2, 1.0, 0.5, 2, 2.0, 0.25),
        "weighted_chan_merge": lambda: sm.weighted_chan_merge(
            2, 2.0, 2.0, 1.0, 2.0, 2, 2.0, 2.0, 3.0, 2.0
        ),
        "entropy_bits_certified": lambda: sm.entropy_bits_certified([0.5, 0.5]),
        "pebay_cov_stats": lambda: sm.pebay_cov_stats(x, y),
        "lag1_autocorr_certified": lambda: sm.lag1_autocorr_certified(y),
        "brier_score_certified": lambda: sm.brier_score_certified([0.2, 0.8], [0.0, 1.0]),
        "log_loss_certified": lambda: sm.log_loss_certified([0.2, 0.8], [0.0, 1.0]),
        "flyvbjerg_petersen_certified_se": lambda: sm.flyvbjerg_petersen_certified_se(y),
        "suffix_scatter_equilibration": lambda: sm.suffix_scatter_equilibration(y),
        "ruiz_equilibrate": lambda: sm.ruiz_equilibrate(a, 5, 1.0e-8),
        "solve_assignment": lambda: sm.solve_assignment(
            [[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]]
        ),
        "solve_quadratic_real": lambda: sm.solve_quadratic_real(1.0, -3.0, 2.0),
        "kahan_triangle_area": lambda: sm.kahan_triangle_area(3.0, 4.0, 5.0),
        "comp_horner": lambda: sm.comp_horner([1.0, 2.0, 3.0], 0.5),
        "comp_clenshaw": lambda: sm.comp_clenshaw([1.0, 2.0, 3.0], 0.5),
        "robust_complex_div": lambda: sm.robust_complex_div(1.0, 2.0, 3.0, 4.0),
        "safe_givens": lambda: sm.safe_givens(3.0, 4.0),
        "mgs2_reorthogonalize": lambda: sm.mgs2_reorthogonalize(a),
        "sym_gev_exact_residual": lambda: sm.sym_gev_exact_residual(
            a, eye, eye, np.array([2.0, 2.0])
        ),
        "sym_gev_exact_rayleigh": lambda: sm.sym_gev_exact_rayleigh(a, eye, vec),
        "sym_gev_b_orthonormalize": lambda: sm.sym_gev_b_orthonormalize(eye, eye),
        "sym_gev_subset_refine": lambda: sm.sym_gev_subset_refine(
            eye, eye, eye, np.ones(2), 1, 1.0e-8
        ),
        "sym_gev_subset_refine_block2": lambda: sm.sym_gev_subset_refine_block2(
            eye,
            np.array([[1.0]]),
            np.array([[1.0]]),
            np.array([1.0]),
            eye,
            np.ones(2),
            1,
            1.0e-8,
        ),
        "ogita_aishima_sygev_refine": lambda: sm.ogita_aishima_sygev_refine(
            eye, eye, eye, np.ones(2), 1, 1.0e-8
        ),
        "spd_solve_refine": lambda: sm.spd_solve_refine(a, vec, 2, 1.0e-10),
        "cell_geometry_certified": lambda: sm.cell_geometry_certified(np.eye(3)),
        "triclinic_cell_certified": lambda: sm.triclinic_cell_certified(
            3.0, 4.0, 5.0, 90.0, 90.0, 90.0
        ),
        "schur_rank1_residual_certified": lambda: sm.schur_rank1_residual_certified(
            4.0, [1.0, 1.0]
        ),
        "dpp_greedy_map_certified": lambda: sm.dpp_greedy_map_certified(a, 2),
        "spd_factor_ozaki_adaptive": lambda: sm.spd_factor_ozaki_adaptive(a),
        "sym_matrix_exp_certified": lambda: sm.sym_matrix_exp_certified(a),
        "sym_matrix_sqrt_certified": lambda: sm.sym_matrix_sqrt_certified(a),
        "sym_gev_subset_refine_compact_wy": lambda: sm.sym_gev_subset_refine_compact_wy(
            eye, eye, eye, np.ones(2), 1, 1.0e-8
        ),
        "sym_gev_cluster_subspace_bound": lambda: sm.sym_gev_cluster_subspace_bound(
            np.diag([1.0, 5.0]), eye, [[1.0], [0.0]], [1.0], 3.0
        ),
        "gsvd_certified_bounds": lambda: sm.gsvd_certified_bounds(
            [[0.6, 0.0], [0.0, 0.8]],
            [[0.8, 0.0], [0.0, 0.6]],
            eye,
            eye,
            eye,
            [0.6, 0.8],
            [0.8, 0.6],
        ),
        "gth_triplet_solve": lambda: sm.gth_triplet_solve(
            [[0.0, 0.4], [0.2, 0.0]], [1.0, 2.0], [0.5, 0.25], [0.5, 0.25]
        ),
        "gth_friedkin_johnsen_solve": lambda: sm.gth_friedkin_johnsen_solve(
            [[0.0, 1.0], [1.0, 0.0]], [0.25, 0.5], [1.0, -1.0]
        ),
        "gth_degroot_stationary": lambda: sm.gth_degroot_stationary(
            [[0.0, 0.5, 0.5], [0.25, 0.0, 0.75], [1.0 / 3.0, 2.0 / 3.0, 0.0]]
        ),
        "gth_triplet_interval_certify": lambda: sm.gth_triplet_interval_certify(
            [[0.0, 0.4], [0.2, 0.0]],
            [[0.0, 0.4], [0.2, 0.0]],
            [1.0, 2.0],
            [0.5, 0.25],
            [0.5, 0.25],
            [0.5, 0.25],
            [0.5, 0.25],
        ),
        "graph_laplacian_effective_resistance": lambda: sm.graph_laplacian_effective_resistance(
            [[0.0, 2.0, 0.0], [2.0, 0.0, 2.0], [0.0, 2.0, 0.0]], 0, 2
        ),
        "weiszfeld_geometric_median_certified": lambda: sm.weiszfeld_geometric_median_certified(
            [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]
        ),
    }


def main() -> None:
    table = calls()
    public = list(sm.__all__)
    missing = [name for name in public if name not in table]
    extra = [name for name in table if name not in public]
    if missing or extra:
        raise SystemExit(f"entry table mismatch missing={missing} extra={extra}")
    report = {"platform": {}, "numeric": {}}
    errors = []
    for name in public:
        try:
            packed = pack(table[name]())
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        bucket = "platform" if name in PLATFORM else "numeric"
        report[bucket][name] = packed
    if errors:
        raise SystemExit("entry calls failed:\n" + "\n".join(errors))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

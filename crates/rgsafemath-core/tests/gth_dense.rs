// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use rgsafemath_core::{
    GTH_CANONICAL_BLOCK, GTH_DEFAULT_MIN_PIVOT, GthBatchWork, GthConfig, GthError, GthWork,
    ReproAcc, TriTrans, TrsmWork, equilibrate_pow2, gth_eliminate_batched_4,
    gth_eliminate_batched_4_with_scratch, gth_eliminate_batched_8,
    gth_eliminate_batched_8_with_scratch, gth_eliminate_front, gth_front_rounding_count,
    gth_solve_batched_4, gth_solve_batched_8, gth_solve_colmajor, gth_sym_eliminate_batched_4,
    gth_sym_eliminate_batched_4_with_scratch, gth_sym_eliminate_batched_8,
    gth_sym_eliminate_batched_8_with_scratch, gth_sym_eliminate_front,
    gth_sym_front_rounding_count, gth_sym_solve_batched_4, gth_sym_solve_batched_8,
    gth_sym_solve_colmajor,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    fn stiff_rate(&mut self, decades: f64, zero_prob: f64) -> f64 {
        if self.unit() < zero_prob {
            return 0.0;
        }
        let exp = -decades * self.unit();
        10.0_f64.powf(exp) * (1.0 + 0.5 * self.unit())
    }
}

/// Forms exact column-major `M` (`p x p`) from nonnegative rates `k_{i -> j}`
/// stored in `low[j * m + i]` (`i != j`) and external exit rates `exit_i`.
/// `M_{ii} = exit_i + sum_{j != i} k_{i -> j}`, `M_{ij} = -k_{i -> j}` (`i != j`).
fn assemble_nonsym_matrix(low: &[f64], m: usize, p: usize, exit_sum: &[f64]) -> Vec<f64> {
    let mut mat = vec![0.0; p * p];
    for i in 0..p {
        let mut acc = ReproAcc::new();
        acc.add(exit_sum[i]);
        for j in 0..p {
            if i != j {
                let rate = low[j * m + i];
                mat[j * p + i] = -rate;
                acc.add(rate);
            }
        }
        mat[i * p + i] = acc.finalize();
    }
    mat
}

/// Forms exact column-major symmetric conductance matrix `H` (`p x p`) from
/// strict lower triangle `low[j * m + i]` (`i > j`) and external exit conductances.
fn assemble_sym_matrix(low: &[f64], m: usize, p: usize, exit_sum: &[f64]) -> Vec<f64> {
    let mut mat = vec![0.0; p * p];
    for i in 0..p {
        let mut acc = ReproAcc::new();
        acc.add(exit_sum[i]);
        for j in 0..p {
            if i != j {
                let c = if i > j {
                    low[j * m + i]
                } else {
                    low[i * m + j]
                };
                mat[j * p + i] = -c;
                acc.add(c);
            }
        }
        mat[i * p + i] = acc.finalize();
    }
    mat
}

/// Computes exact componentwise backward residual `max_i |(A x - b)_i| / (|A| |x| + |b|)_i`.
fn max_componentwise_residual(mat: &[f64], p: usize, trans: TriTrans, x: &[f64], b: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..p {
        let mut r_acc = ReproAcc::new();
        let mut scale = b[i].abs();
        r_acc.add(-b[i]);
        for j in 0..p {
            let a_ij = match trans {
                TriTrans::NoTrans => mat[j * p + i],
                TriTrans::Trans => mat[i * p + j],
            };
            r_acc.add_prod(a_ij, x[j]);
            scale += a_ij.abs() * x[j].abs();
        }
        let resid = r_acc.finalize().abs();
        if scale > 0.0 {
            worst = worst.max(resid / scale);
        } else {
            worst = worst.max(resid);
        }
    }
    worst
}

#[test]
fn stiff_nonsym_front_solve_forward_and_adjoint() {
    let mut rng = SplitMix64(0xDEAD_BEEF_1234_5678);
    let cfg = GthConfig::canonical();
    let mut work = GthWork::new();
    let mut trsm_work = TrsmWork::new();

    for &(p, c, out_cols, nrhs, decades) in &[
        (1, 0, 1, 1, 20.0),
        (4, 3, 2, 3, 80.0),
        (6, 5, 2, 4, 150.0),
        (7, 4, 2, 3, 180.0),
        (32, 8, 3, 5, 200.0),
        (33, 7, 2, 4, 220.0),
        (73, 11, 2, 6, 250.0),
    ] {
        let m = p + c;
        let cols = out_cols + nrhs;
        let mut low = vec![0.0; m * p];
        for j in 0..p {
            for i in 0..m {
                if i != j {
                    low[j * m + i] = rng.stiff_rate(decades, 0.25);
                }
            }
        }
        let mut up = vec![0.0; p * cols];
        let mut exit_sum = vec![0.0; p];
        for q in 0..out_cols {
            for i in 0..p {
                let v = if q + 1 == out_cols {
                    // Guarantee positive escape so every state is transient.
                    rng.stiff_rate(decades * 0.5, 0.0) + 1e-180
                } else {
                    rng.stiff_rate(decades, 0.2)
                };
                up[q * p + i] = v;
                exit_sum[i] += v;
            }
        }
        // Signed RHS columns (e.g. mixed committor/MFPT/sensitivity RHS).
        for r in 0..nrhs {
            for i in 0..p {
                up[(out_cols + r) * p + i] = if r == 0 {
                    1.0
                } else if r == 1 {
                    up[i]
                } else {
                    (rng.unit() - 0.5) * 10.0
                };
            }
        }

        let low_orig = low.clone();
        let up_orig = up.clone();
        let mat = assemble_nonsym_matrix(&low_orig, m, p, &exit_sum);

        let mut pivot = vec![0.0; p];
        let mut next = vec![0.0; c * cols];
        gth_eliminate_front(
            &mut low, &mut up, out_cols, &mut pivot, &mut next, &cfg, &mut work,
        )
        .expect("nonsym front elimination must succeed");

        for &d in &pivot {
            assert!(d.is_finite() && d > 0.0);
        }

        // Solve M X = B (forward) for all RHS columns.
        let mut b_fwd = up_orig[out_cols * p..].to_vec();
        gth_solve_colmajor(
            &low,
            p,
            m,
            &pivot,
            &mut b_fwd,
            nrhs,
            p,
            TriTrans::NoTrans,
            &mut trsm_work,
        )
        .expect("forward solve");

        for r in 0..nrhs {
            let x = &b_fwd[r * p..(r + 1) * p];
            let rhs = &up_orig[(out_cols + r) * p..(out_cols + r + 1) * p];
            let err = max_componentwise_residual(&mat, p, TriTrans::NoTrans, x, rhs);
            assert!(
                err < 1e-11,
                "forward residual too large for (p={p}, c={c}, r={r}): {err:e}"
            );
            // Nonnegative RHS -> nonnegative solution by M-matrix inverse positivity.
            if r <= 1 {
                for &v in x {
                    assert!(
                        v >= 0.0,
                        "M-matrix inverse must preserve nonnegativity: {v:e}"
                    );
                }
            }
        }

        // Solve M^T Y = B (adjoint) using the SAME factorization.
        let mut b_adj = up_orig[out_cols * p..].to_vec();
        gth_solve_colmajor(
            &low,
            p,
            m,
            &pivot,
            &mut b_adj,
            nrhs,
            p,
            TriTrans::Trans,
            &mut trsm_work,
        )
        .expect("adjoint solve");

        for r in 0..nrhs {
            let y = &b_adj[r * p..(r + 1) * p];
            let rhs = &up_orig[(out_cols + r) * p..(out_cols + r + 1) * p];
            let err = max_componentwise_residual(&mat, p, TriTrans::Trans, y, rhs);
            assert!(
                err < 1e-11,
                "adjoint residual too large for (p={p}, c={c}, r={r}): {err:e}"
            );
        }

        // Verify Schur complement `next = L_21 * (I - L_11)^{-1} * up_orig = K_{21} M_{11}^{-1} up_orig`
        // for nonnegative columns: since `low_orig[j*m + p + b]` holds K_{p+b, j},
        // `next[q * c + b]` equals `sum_j K_{p+b, j} * (M_{11}^{-1} up_q)_j`.
        if c > 0 {
            let mut x_all = up_orig.clone();
            gth_solve_colmajor(
                &low,
                p,
                m,
                &pivot,
                &mut x_all,
                cols,
                p,
                TriTrans::NoTrans,
                &mut trsm_work,
            )
            .expect("all-cols solve");

            for q in 0..cols {
                for b in 0..c {
                    let mut acc = ReproAcc::new();
                    let mut scale = 0.0_f64;
                    for j in 0..p {
                        let k_bj = low_orig[j * m + p + b];
                        let x_jq = x_all[q * p + j];
                        acc.add_prod(k_bj, x_jq);
                        scale += k_bj.abs() * x_jq.abs();
                    }
                    let got = next[q * c + b];
                    let expected = acc.finalize();
                    let diff = (got - expected).abs();
                    let tol = 1e-11 * scale.max(expected.abs()).max(1e-300);
                    assert!(
                        diff <= tol,
                        "Schur mismatch (p={p}, c={c}, q={q}, b={b}): got={got:e} exp={expected:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn detailed_balance_symmetric_matches_nonsymmetric() {
    let mut rng = SplitMix64(0xCAFE_BABE_9876_5432);
    let cfg = GthConfig::canonical();
    let mut work_sym = GthWork::new();
    let mut work_ns = GthWork::new();
    let mut trsm_work = TrsmWork::new();

    for &(p, c, decades) in &[
        (1, 2, 20.0),
        (5, 4, 80.0),
        (6, 3, 100.0),
        (33, 9, 120.0),
        (68, 12, 140.0),
    ] {
        let m = p + c;
        // Stationary weights pi_i spanning 40 decades, conductances C_{ij} = C_{ji} spanning `decades`.
        let pi: Vec<f64> = (0..m).map(|_| rng.stiff_rate(30.0, 0.0) + 1e-40).collect();

        let mut low_sym = vec![0.0; m * p];
        for j in 0..p {
            for i in j + 1..m {
                low_sym[j * m + i] = rng.stiff_rate(decades, 0.2);
            }
        }
        // Exit conductances c_i^{exit} to an absorbing sink B, plus RHS = pi_i (for MFPT).
        let mut up_sym = vec![0.0; p * 2];
        for i in 0..p {
            up_sym[i] = rng.stiff_rate(decades * 0.5, 0.0) + 1e-160;
            up_sym[p + i] = pi[i];
        }

        // Build equivalent nonsymmetric CTMC rates k_{i -> j} = C_{ij} / pi_i.
        // In nonsymmetric front, `up` has `c` border rate columns + 1 exit column + 1 RHS (all ones).
        let mut low_ns = vec![0.0; m * p];
        for j in 0..p {
            for i in 0..p {
                if i != j {
                    let cij = if i > j {
                        low_sym[j * m + i]
                    } else {
                        low_sym[i * m + j]
                    };
                    low_ns[j * m + i] = cij / pi[i];
                }
            }
            for b in 0..c {
                // Rate from border state p+b into pivot j is C_{p+b, j} / pi_{p+b}.
                low_ns[j * m + p + b] = low_sym[j * m + p + b] / pi[p + b];
            }
        }
        let ns_out_cols = c + 1;
        let ns_cols = ns_out_cols + 1;
        let mut up_ns = vec![0.0; p * ns_cols];
        for b in 0..c {
            for i in 0..p {
                // Rate from pivot i to border state p+b is C_{p+b, i} / pi_i.
                up_ns[b * p + i] = low_sym[i * m + p + b] / pi[i];
            }
        }
        for i in 0..p {
            up_ns[c * p + i] = up_sym[i] / pi[i];
            up_ns[(c + 1) * p + i] = 1.0;
        }

        let low_sym_orig = low_sym.clone();
        let up_sym_orig = up_sym.clone();

        let mut piv_sym = vec![0.0; p];
        let mut next_low = vec![0.0; c * c];
        let mut next_up = vec![0.0; c * 2];
        gth_sym_eliminate_front(
            &mut low_sym,
            &mut up_sym,
            1,
            &mut piv_sym,
            &mut next_low,
            &mut next_up,
            &cfg,
            &mut work_sym,
        )
        .expect("sym elimination");

        let mut piv_ns = vec![0.0; p];
        let mut next_ns = vec![0.0; c * ns_cols];
        gth_eliminate_front(
            &mut low_ns,
            &mut up_ns,
            ns_out_cols,
            &mut piv_ns,
            &mut next_ns,
            &cfg,
            &mut work_ns,
        )
        .expect("nonsym elimination");

        // Compare border-to-border Schur conductances: `next_low[j*c + i] == pi_{p+i} * next_ns[j*c + i]` for i > j.
        for j in 0..c {
            for i in 0..c {
                if i <= j {
                    assert_eq!(
                        next_low[j * c + i],
                        0.0,
                        "upper/diag of next_low must be zero"
                    );
                } else {
                    let sym_c = next_low[j * c + i];
                    let ns_c = pi[p + i] * next_ns[j * c + i];
                    let rel = (sym_c - ns_c).abs() / sym_c.abs().max(ns_c.abs()).max(1e-300);
                    assert!(
                        rel < 1e-10,
                        "border Schur conductance mismatch (p={p}, c={c}, i={i}, j={j}): sym={sym_c:e} ns={ns_c:e} rel={rel:e}"
                    );
                }
            }
        }

        // Compare border exit conductance & MFPT Schur update:
        // `next_up[0*c + b] == pi_{p+b} * next_ns[c*c + b]`
        // `next_up[1*c + b] == pi_{p+b} * next_ns[(c+1)*c + b]`
        for b in 0..c {
            let sym_exit = next_up[b];
            let ns_exit = pi[p + b] * next_ns[c * c + b];
            let rel_exit =
                (sym_exit - ns_exit).abs() / sym_exit.abs().max(ns_exit.abs()).max(1e-300);
            assert!(rel_exit < 1e-10, "border exit mismatch: rel={rel_exit:e}");

            let sym_tau = next_up[c + b];
            let ns_tau = pi[p + b] * next_ns[(c + 1) * c + b];
            let rel_tau = (sym_tau - ns_tau).abs() / sym_tau.abs().max(ns_tau.abs()).max(1e-300);
            assert!(rel_tau < 1e-10, "border MFPT RHS mismatch: rel={rel_tau:e}");
        }

        // Verify symmetric solve H x = b directly against assembled H (`exit_sum` includes border conductances).
        let mut total_exit = vec![0.0; p];
        for i in 0..p {
            let mut acc = ReproAcc::new();
            acc.add(up_sym_orig[i]);
            for &v in &low_sym_orig[i * m + p..i * m + p + c] {
                acc.add(v);
            }
            total_exit[i] = acc.finalize();
        }
        let h_mat = assemble_sym_matrix(&low_sym_orig, m, p, &total_exit);
        let mut rhs_sym = up_sym_orig.clone();
        gth_sym_solve_colmajor(&low_sym, p, m, &piv_sym, &mut rhs_sym, 2, p, &mut trsm_work)
            .expect("sym solve");
        for r in 0..2 {
            let x = &rhs_sym[r * p..(r + 1) * p];
            let b = &up_sym_orig[r * p..(r + 1) * p];
            let err = max_componentwise_residual(&h_mat, p, TriTrans::NoTrans, x, b);
            assert!(
                err < 1e-11,
                "sym solve residual too large (p={p}, r={r}): {err:e}"
            );
        }
    }
}

#[test]
fn batched_4_and_8_match_scalar_elimination_and_solve() {
    let mut rng = SplitMix64(0x1122_3344_5566_7788);
    let mut bwork = GthBatchWork::with_capacity(16, 4);
    let mut swork = GthWork::new();
    let mut trsm_work = TrsmWork::new();
    let cfg = GthConfig::canonical();

    for &(p, c, out_cols, rhs_cols) in &[(1, 0, 1, 1), (4, 3, 2, 2), (9, 5, 2, 3)] {
        let m = p + c;
        let cols = out_cols + rhs_cols;

        // --- Nonsymmetric 4-lane ---
        let mut low4 = vec![[0.0; 4]; m * p];
        let mut up4 = vec![[0.0; 4]; p * cols];
        let mut piv4 = vec![[0.0; 4]; p];
        let mut next4 = vec![[0.0; 4]; c * cols];

        for lane in 0..4 {
            for j in 0..p {
                for i in 0..m {
                    if i != j {
                        low4[j * m + i][lane] = rng.stiff_rate(40.0, 0.2);
                    }
                }
            }
            for q in 0..out_cols {
                for i in 0..p {
                    up4[q * p + i][lane] = rng.stiff_rate(20.0, 0.0) + 1e-20;
                }
            }
            for r in 0..rhs_cols {
                for i in 0..p {
                    up4[(out_cols + r) * p + i][lane] = (rng.unit() - 0.3) * 3.0;
                }
            }
        }
        let low4_orig = low4.clone();
        let up4_orig = up4.clone();

        gth_eliminate_batched_4_with_scratch(
            &mut low4,
            &mut up4,
            out_cols,
            &mut piv4,
            &mut next4,
            GTH_DEFAULT_MIN_PIVOT,
            &mut bwork,
        )
        .expect("batched 4 nonsym");

        // Also check convenience wrapper agrees bit-for-bit.
        let mut low4_w = low4_orig.clone();
        let mut up4_w = up4_orig.clone();
        let mut piv4_w = vec![[0.0; 4]; p];
        let mut next4_w = vec![[0.0; 4]; c * cols];
        gth_eliminate_batched_4(
            &mut low4_w,
            &mut up4_w,
            out_cols,
            &mut piv4_w,
            &mut next4_w,
            GTH_DEFAULT_MIN_PIVOT,
        )
        .expect("batched 4 wrapper");
        assert_eq!(low4, low4_w);
        assert_eq!(up4, up4_w);
        assert_eq!(piv4, piv4_w);
        assert_eq!(next4, next4_w);

        let mut b4_fwd = up4_orig[out_cols * p..].to_vec();
        gth_solve_batched_4(
            &low4,
            p,
            m,
            &piv4,
            &mut b4_fwd,
            rhs_cols,
            p,
            TriTrans::NoTrans,
            &mut bwork,
        )
        .expect("solve batched 4 fwd");
        let mut b4_adj = up4_orig[out_cols * p..].to_vec();
        gth_solve_batched_4(
            &low4,
            p,
            m,
            &piv4,
            &mut b4_adj,
            rhs_cols,
            p,
            TriTrans::Trans,
            &mut bwork,
        )
        .expect("solve batched 4 adj");

        for lane in 0..4 {
            let mut low_s: Vec<f64> = low4_orig.iter().map(|v| v[lane]).collect();
            let mut up_s: Vec<f64> = up4_orig.iter().map(|v| v[lane]).collect();
            let mut piv_s = vec![0.0; p];
            let mut next_s = vec![0.0; c * cols];
            gth_eliminate_front(
                &mut low_s,
                &mut up_s,
                out_cols,
                &mut piv_s,
                &mut next_s,
                &cfg,
                &mut swork,
            )
            .expect("scalar nonsym");

            for i in 0..p {
                let rel = (piv4[i][lane] - piv_s[i]).abs() / piv_s[i].abs().max(1e-300);
                assert!(rel < 1e-12, "batched4 pivot rel={rel:e}");
            }
            for i in 0..c * cols {
                let rel = (next4[i][lane] - next_s[i]).abs() / next_s[i].abs().max(1e-300);
                assert!(rel < 1e-11, "batched4 next rel={rel:e}");
            }

            let mut b_s: Vec<f64> = up4_orig[out_cols * p..].iter().map(|v| v[lane]).collect();
            gth_solve_colmajor(
                &low_s,
                p,
                m,
                &piv_s,
                &mut b_s,
                rhs_cols,
                p,
                TriTrans::NoTrans,
                &mut trsm_work,
            )
            .expect("scalar fwd");
            for i in 0..b_s.len() {
                let rel = (b4_fwd[i][lane] - b_s[i]).abs() / b_s[i].abs().max(1e-300);
                assert!(rel < 1e-11, "batched4 fwd solve rel={rel:e}");
            }

            let mut b_st: Vec<f64> = up4_orig[out_cols * p..].iter().map(|v| v[lane]).collect();
            gth_solve_colmajor(
                &low_s,
                p,
                m,
                &piv_s,
                &mut b_st,
                rhs_cols,
                p,
                TriTrans::Trans,
                &mut trsm_work,
            )
            .expect("scalar adj");
            for i in 0..b_st.len() {
                let rel = (b4_adj[i][lane] - b_st[i]).abs() / b_st[i].abs().max(1e-300);
                assert!(rel < 1e-11, "batched4 adj solve rel={rel:e}");
            }
        }

        // --- Nonsymmetric 8-lane ---
        let mut low8 = vec![[0.0; 8]; m * p];
        let mut up8 = vec![[0.0; 8]; p * cols];
        let mut piv8 = vec![[0.0; 8]; p];
        let mut next8 = vec![[0.0; 8]; c * cols];
        for lane in 0..8 {
            for j in 0..p {
                for i in 0..m {
                    if i != j {
                        low8[j * m + i][lane] = rng.stiff_rate(40.0, 0.2);
                    }
                }
            }
            for q in 0..out_cols {
                for i in 0..p {
                    up8[q * p + i][lane] = rng.stiff_rate(20.0, 0.0) + 1e-20;
                }
            }
            for r in 0..rhs_cols {
                for i in 0..p {
                    up8[(out_cols + r) * p + i][lane] = (rng.unit() - 0.5) * 4.0;
                }
            }
        }
        let low8_orig = low8.clone();
        let up8_orig = up8.clone();
        gth_eliminate_batched_8_with_scratch(
            &mut low8,
            &mut up8,
            out_cols,
            &mut piv8,
            &mut next8,
            GTH_DEFAULT_MIN_PIVOT,
            &mut bwork,
        )
        .expect("batched 8 nonsym");

        let mut low8_w = low8_orig.clone();
        let mut up8_w = up8_orig.clone();
        let mut piv8_w = vec![[0.0; 8]; p];
        let mut next8_w = vec![[0.0; 8]; c * cols];
        gth_eliminate_batched_8(
            &mut low8_w,
            &mut up8_w,
            out_cols,
            &mut piv8_w,
            &mut next8_w,
            GTH_DEFAULT_MIN_PIVOT,
        )
        .expect("batched 8 wrapper");
        assert_eq!(piv8, piv8_w);
        assert_eq!(next8, next8_w);

        let mut b8 = up8_orig[out_cols * p..].to_vec();
        gth_solve_batched_8(
            &low8,
            p,
            m,
            &piv8,
            &mut b8,
            rhs_cols,
            p,
            TriTrans::NoTrans,
            &mut bwork,
        )
        .expect("solve batched 8");
        for lane in 0..8 {
            let mut low_s: Vec<f64> = low8_orig.iter().map(|v| v[lane]).collect();
            let mut up_s: Vec<f64> = up8_orig.iter().map(|v| v[lane]).collect();
            let mut piv_s = vec![0.0; p];
            let mut next_s = vec![0.0; c * cols];
            gth_eliminate_front(
                &mut low_s,
                &mut up_s,
                out_cols,
                &mut piv_s,
                &mut next_s,
                &cfg,
                &mut swork,
            )
            .expect("scalar8 nonsym");
            let mut b_s: Vec<f64> = up8_orig[out_cols * p..].iter().map(|v| v[lane]).collect();
            gth_solve_colmajor(
                &low_s,
                p,
                m,
                &piv_s,
                &mut b_s,
                rhs_cols,
                p,
                TriTrans::NoTrans,
                &mut trsm_work,
            )
            .expect("scalar8 solve");
            for i in 0..b_s.len() {
                let rel = (b8[i][lane] - b_s[i]).abs() / b_s[i].abs().max(1e-300);
                assert!(rel < 1e-11, "batched8 solve rel={rel:e}");
            }
        }

        // --- Symmetric 4-lane & 8-lane ---
        let mut slow4 = vec![[0.0; 4]; m * p];
        let mut sup4 = vec![[0.0; 4]; p * cols];
        let mut spiv4 = vec![[0.0; 4]; p];
        let mut snlow4 = vec![[0.0; 4]; c * c];
        let mut snup4 = vec![[0.0; 4]; c * cols];
        for lane in 0..4 {
            for j in 0..p {
                for i in j + 1..m {
                    slow4[j * m + i][lane] = rng.stiff_rate(40.0, 0.2);
                }
            }
            for q in 0..out_cols {
                for i in 0..p {
                    sup4[q * p + i][lane] = rng.stiff_rate(20.0, 0.0) + 1e-20;
                }
            }
            for r in 0..rhs_cols {
                for i in 0..p {
                    sup4[(out_cols + r) * p + i][lane] = rng.unit() + 0.1;
                }
            }
        }
        let slow4_orig = slow4.clone();
        let sup4_orig = sup4.clone();
        gth_sym_eliminate_batched_4_with_scratch(
            &mut slow4,
            &mut sup4,
            out_cols,
            &mut spiv4,
            &mut snlow4,
            &mut snup4,
            GTH_DEFAULT_MIN_PIVOT,
            &mut bwork,
        )
        .expect("sym batched 4");

        let mut slow4_w = slow4_orig.clone();
        let mut sup4_w = sup4_orig.clone();
        let mut spiv4_w = vec![[0.0; 4]; p];
        let mut snlow4_w = vec![[0.0; 4]; c * c];
        let mut snup4_w = vec![[0.0; 4]; c * cols];
        gth_sym_eliminate_batched_4(
            &mut slow4_w,
            &mut sup4_w,
            out_cols,
            &mut spiv4_w,
            &mut snlow4_w,
            &mut snup4_w,
            GTH_DEFAULT_MIN_PIVOT,
        )
        .expect("sym batched 4 wrapper");
        assert_eq!(spiv4, spiv4_w);
        assert_eq!(snlow4, snlow4_w);

        let mut sb4 = sup4_orig[out_cols * p..].to_vec();
        gth_sym_solve_batched_4(&slow4, p, m, &spiv4, &mut sb4, rhs_cols, p, &mut bwork)
            .expect("sym solve batched 4");

        for lane in 0..4 {
            let mut low_s: Vec<f64> = slow4_orig.iter().map(|v| v[lane]).collect();
            let mut up_s: Vec<f64> = sup4_orig.iter().map(|v| v[lane]).collect();
            let mut piv_s = vec![0.0; p];
            let mut nlow_s = vec![0.0; c * c];
            let mut nup_s = vec![0.0; c * cols];
            gth_sym_eliminate_front(
                &mut low_s,
                &mut up_s,
                out_cols,
                &mut piv_s,
                &mut nlow_s,
                &mut nup_s,
                &cfg,
                &mut swork,
            )
            .expect("scalar sym4");
            for i in 0..c * c {
                let rel = (snlow4[i][lane] - nlow_s[i]).abs() / nlow_s[i].abs().max(1e-300);
                assert!(rel < 1e-11, "sym batched4 next_low rel={rel:e}");
            }
            let mut b_s: Vec<f64> = sup4_orig[out_cols * p..].iter().map(|v| v[lane]).collect();
            gth_sym_solve_colmajor(&low_s, p, m, &piv_s, &mut b_s, rhs_cols, p, &mut trsm_work)
                .expect("scalar sym4 solve");
            for i in 0..b_s.len() {
                let rel = (sb4[i][lane] - b_s[i]).abs() / b_s[i].abs().max(1e-300);
                assert!(rel < 1e-11, "sym batched4 solve rel={rel:e}");
            }
        }

        // Symmetric 8-lane
        let mut slow8 = vec![[0.0; 8]; m * p];
        let mut sup8 = vec![[0.0; 8]; p * cols];
        let mut spiv8 = vec![[0.0; 8]; p];
        let mut snlow8 = vec![[0.0; 8]; c * c];
        let mut snup8 = vec![[0.0; 8]; c * cols];
        for lane in 0..8 {
            for j in 0..p {
                for i in j + 1..m {
                    slow8[j * m + i][lane] = rng.stiff_rate(40.0, 0.2);
                }
            }
            for q in 0..out_cols {
                for i in 0..p {
                    sup8[q * p + i][lane] = rng.stiff_rate(20.0, 0.0) + 1e-20;
                }
            }
            for r in 0..rhs_cols {
                for i in 0..p {
                    sup8[(out_cols + r) * p + i][lane] = rng.unit() + 0.1;
                }
            }
        }
        let slow8_orig = slow8.clone();
        let sup8_orig = sup8.clone();
        gth_sym_eliminate_batched_8_with_scratch(
            &mut slow8,
            &mut sup8,
            out_cols,
            &mut spiv8,
            &mut snlow8,
            &mut snup8,
            GTH_DEFAULT_MIN_PIVOT,
            &mut bwork,
        )
        .expect("sym batched 8");

        let mut slow8_w = slow8_orig.clone();
        let mut sup8_w = sup8_orig.clone();
        let mut spiv8_w = vec![[0.0; 8]; p];
        let mut snlow8_w = vec![[0.0; 8]; c * c];
        let mut snup8_w = vec![[0.0; 8]; c * cols];
        gth_sym_eliminate_batched_8(
            &mut slow8_w,
            &mut sup8_w,
            out_cols,
            &mut spiv8_w,
            &mut snlow8_w,
            &mut snup8_w,
            GTH_DEFAULT_MIN_PIVOT,
        )
        .expect("sym batched 8 wrapper");
        assert_eq!(spiv8, spiv8_w);

        let mut sb8 = sup8_orig[out_cols * p..].to_vec();
        gth_sym_solve_batched_8(&slow8, p, m, &spiv8, &mut sb8, rhs_cols, p, &mut bwork)
            .expect("sym solve batched 8");

        for lane in 0..8 {
            let mut low_s: Vec<f64> = slow8_orig.iter().map(|v| v[lane]).collect();
            let mut up_s: Vec<f64> = sup8_orig.iter().map(|v| v[lane]).collect();
            let mut piv_s = vec![0.0; p];
            let mut nlow_s = vec![0.0; c * c];
            let mut nup_s = vec![0.0; c * cols];
            gth_sym_eliminate_front(
                &mut low_s,
                &mut up_s,
                out_cols,
                &mut piv_s,
                &mut nlow_s,
                &mut nup_s,
                &cfg,
                &mut swork,
            )
            .expect("scalar sym8");
            let mut b_s: Vec<f64> = sup8_orig[out_cols * p..].iter().map(|v| v[lane]).collect();
            gth_sym_solve_colmajor(&low_s, p, m, &piv_s, &mut b_s, rhs_cols, p, &mut trsm_work)
                .expect("scalar sym8 solve");
            for i in 0..b_s.len() {
                let rel = (sb8[i][lane] - b_s[i]).abs() / b_s[i].abs().max(1e-300);
                assert!(rel < 1e-11, "sym batched8 solve rel={rel:e}");
            }
        }
    }
}

#[test]
fn bit_exact_across_cache_tiles_and_parallel_modes() {
    let mut rng = SplitMix64(0x55AA_55AA_F00D_CAFE);
    let (p, c, cols) = (75, 29, 20);
    let m = p + c;
    let mut low_base = vec![0.0; m * p];
    for j in 0..p {
        for i in 0..m {
            if i != j {
                low_base[j * m + i] = rng.stiff_rate(50.0, 0.2);
            }
        }
    }
    let mut up_base = vec![0.0; p * cols];
    for v in &mut up_base {
        *v = rng.stiff_rate(30.0, 0.0) + 1e-30;
    }

    let configs = [
        GthConfig::canonical().with_parallel(false),
        GthConfig::canonical().with_parallel(true).with_grain(64),
        GthConfig {
            mc: 32,
            kc: 32,
            nc: 32,
            strip: 24,
            ..GthConfig::canonical().with_parallel(false)
        },
        GthConfig {
            mc: 64,
            kc: 48,
            nc: 48,
            strip: 40,
            ..GthConfig::canonical().with_parallel(true).with_grain(128)
        },
    ];

    let mut ref_low = Vec::new();
    let mut ref_up = Vec::new();
    let mut ref_piv = Vec::new();
    let mut ref_next = Vec::new();

    for (idx, cfg) in configs.iter().enumerate() {
        let mut low = low_base.clone();
        let mut up = up_base.clone();
        let mut piv = vec![0.0; p];
        let mut next = vec![0.0; c * cols];
        let mut work = GthWork::with_capacity(p, cfg);
        gth_eliminate_front(&mut low, &mut up, cols, &mut piv, &mut next, cfg, &mut work)
            .expect("nonsym");
        if idx == 0 {
            ref_low = low;
            ref_up = up;
            ref_piv = piv;
            ref_next = next;
        } else {
            assert_eq!(
                low.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_low.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                up.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_up.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                piv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_piv.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                next.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_next.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    // Same 0-bit invariance test for symmetric conductance elimination.
    let mut sym_low_base = vec![0.0; m * p];
    for j in 0..p {
        for i in j + 1..m {
            sym_low_base[j * m + i] = rng.stiff_rate(50.0, 0.2);
        }
    }
    let mut ref_slow = Vec::new();
    let mut ref_snlow = Vec::new();
    let mut ref_snup = Vec::new();
    let mut ref_spiv = Vec::new();

    for (idx, cfg) in configs.iter().enumerate() {
        let mut low = sym_low_base.clone();
        let mut up = up_base.clone();
        let mut piv = vec![0.0; p];
        let mut next_low = vec![0.0; c * c];
        let mut next_up = vec![0.0; c * cols];
        let mut work = GthWork::with_capacity(p, cfg);
        gth_sym_eliminate_front(
            &mut low,
            &mut up,
            cols,
            &mut piv,
            &mut next_low,
            &mut next_up,
            cfg,
            &mut work,
        )
        .expect("sym");
        if idx == 0 {
            ref_slow = low;
            ref_snlow = next_low;
            ref_snup = next_up;
            ref_spiv = piv;
        } else {
            assert_eq!(
                low.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_slow.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                next_low.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_snlow.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                next_up.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_snup.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                piv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ref_spiv.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn error_paths_equilibrate_and_rounding_bounds() {
    let cfg = GthConfig::for_host();
    let mut work = GthWork::new();

    // Empty front OK
    assert_eq!(
        gth_eliminate_front(&mut [], &mut [], 0, &mut [], &mut [], &cfg, &mut work),
        Ok(())
    );
    assert_eq!(
        gth_sym_eliminate_front(
            &mut [],
            &mut [],
            0,
            &mut [],
            &mut [],
            &mut [],
            &cfg,
            &mut work
        ),
        Ok(())
    );

    // Shape mismatch
    assert_eq!(
        gth_eliminate_front(
            &mut [0.0; 3],
            &mut [1.0; 2],
            1,
            &mut [0.0; 2],
            &mut [],
            &cfg,
            &mut work
        ),
        Err(GthError::ShapeMismatch)
    );

    // Negative rate rejected, negative signed RHS accepted
    assert_eq!(
        gth_eliminate_front(
            &mut [0.0, -1.0, 1.0, 0.0],
            &mut [1.0, 1.0],
            1,
            &mut [0.0; 2],
            &mut [],
            &cfg,
            &mut work
        ),
        Err(GthError::NegativeInput)
    );
    assert_eq!(
        gth_eliminate_front(
            &mut [0.0, 1.0, 1.0, 0.0],
            &mut [1.0, 1.0, -5.0, -2.0],
            1,
            &mut [0.0; 2],
            &mut [],
            &cfg,
            &mut work
        ),
        Ok(())
    );

    // NaN input rejected
    assert_eq!(
        gth_eliminate_front(
            &mut [0.0, f64::NAN, 1.0, 0.0],
            &mut [1.0, 1.0],
            1,
            &mut [0.0; 2],
            &mut [],
            &cfg,
            &mut work
        ),
        Err(GthError::NonFiniteInput)
    );

    // Zero exit -> disconnected pivot -> PivotTooSmall
    assert!(matches!(
        gth_eliminate_front(
            &mut [0.0, 0.0, 0.0, 0.0],
            &mut [0.0, 0.0],
            1,
            &mut [0.0; 2],
            &mut [],
            &cfg,
            &mut work
        ),
        Err(GthError::PivotTooSmall { index: 0, .. })
    ));

    // Pivot overflow
    assert!(matches!(
        gth_eliminate_front(
            &mut [0.0, 0.0, f64::MAX, 0.0],
            &mut [f64::MAX, 1.0],
            1,
            &mut [0.0; 2],
            &mut [],
            &cfg,
            &mut work
        ),
        Err(GthError::PivotOverflow { index: 0, .. })
    ));

    // Power-of-two equilibration preserves mantissa bits exactly
    for &rate in &[1e-250, 3.141592653589793e-80, 1.5, 7.25e120, 1e290] {
        let s = equilibrate_pow2(rate);
        assert!(s.is_finite() && s > 0.0);
        // s is an exact power of two -> mantissa bits are 0.
        assert_eq!(s.to_bits() & ((1u64 << 52) - 1), 0);
        let scaled = rate * s;
        assert!(
            (1.0..2.0).contains(&scaled),
            "scaled={scaled:e} for rate={rate:e}"
        );
        assert_eq!(
            scaled.to_bits() & ((1u64 << 52) - 1),
            rate.to_bits() & ((1u64 << 52) - 1)
        );
    }

    // Rounding count monotonicity & symmetric <= nonsymmetric
    for &(p, c) in &[(16, 4), (32, 8), (64, 16), (128, 32)] {
        let r_ns = gth_front_rounding_count(p, c, GTH_CANONICAL_BLOCK);
        let r_sym = gth_sym_front_rounding_count(p, c, GTH_CANONICAL_BLOCK);
        assert!(r_sym > 0 && r_ns >= r_sym);
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Public API and property-based tests for `lanes`, AoSoA batched compensated
//! reductions, and blocked multi-RHS `trsm_dot2`.

#![cfg(not(target_os = "wasi"))]

use proptest::prelude::*;
use rgsafemath_core::lanes::sum::Acc;
use rgsafemath_core::lanes::{Eight, Four, Job, Job4, dispatch, dispatch4, two_sum};
use rgsafemath_core::{
    ReproAcc, TriDiag, TriSign, TriTrans, TriUpLo, TrsmWork, col_sums_colmajor,
    col_sums_nonneg_colmajor, dot_nonneg_batched_4, dot_nonneg_batched_8, dot2_batched_4,
    dot2_batched_8, dot2_scalar_batched_4, dot2_scalar_batched_8, row_sums_colmajor, sum_nonneg,
    sum_nonneg_batched_4, sum_nonneg_batched_8, sum2_batched_4, sum2_batched_8,
    trsm_dot2_batched_4_colmajor_with_work, trsm_dot2_batched_8_colmajor_with_work,
    trsm_dot2_colmajor, trsm_dot2_colmajor_with_work,
};

#[derive(Clone, Copy)]
struct DownstreamJob4<'a>(&'a [[f64; 4]]);

impl Job4 for DownstreamJob4<'_> {
    type Out = [f64; 4];

    #[inline(always)]
    fn run<F: Four>(self) -> Self::Out {
        let mut acc = Acc::<F, false>::new(F::splat(0.0));
        for row in self.0 {
            let v = F::load(row);
            let (s, e) = two_sum(v, F::splat(0.5));
            acc = acc.add(s).add(e);
        }
        acc.value().array()
    }
}

#[derive(Clone, Copy)]
struct DownstreamJob8<'a>(&'a [[f64; 8]]);

impl Job for DownstreamJob8<'_> {
    type Out = [f64; 8];

    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let mut acc = Acc::<E, false>::new(E::splat(0.0));
        for row in self.0 {
            acc = acc.add(E::load(row));
        }
        acc.value().array()
    }
}

#[test]
fn external_crate_can_author_job4_and_job8() {
    let d4 = [[1.0e16, 2.0, 3.0, 4.0], [-1.0e16, 0.5, -1.0, 0.25]];
    let r4 = dispatch4(DownstreamJob4(&d4));
    assert_eq!(r4, [1.0, 3.5, 3.0, 5.25]);

    let d8 = [
        [1.0e16, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        [-1.0e16, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [2.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let r8 = dispatch(DownstreamJob8(&d8));
    assert_eq!(r8, [2.25, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]);
}

#[test]
fn subtraction_free_trsm_preserves_multiscale_stiff_rates() {
    // 30-decade stiff M-matrix triangular solve:
    // (I - M) y = b, (S - W) x = y with all entries >= 0 and positive diagonal S_i.
    // Standard subtraction would cancel; SubtractionFree stays strictly positive and accurate.
    let n = 12usize;
    let mut m_cm = vec![0.0_f64; n * n];
    let mut w_cm = vec![0.0_f64; n * n];
    let mut s_diag = vec![0.0_f64; n];
    for j in 0..n {
        let scale = 10.0_f64.powi(-2 * (j as i32));
        for i in j + 1..n {
            m_cm[j * n + i] = 0.05 * 10.0_f64.powi(-((i - j) as i32));
        }
        for i in 0..j {
            w_cm[j * n + i] = 0.1 * scale * 10.0_f64.powi(-((j - i) as i32));
        }
        s_diag[j] = scale * (2.0 + 0.1 * j as f64);
    }

    let x_true: Vec<f64> = (0..n).map(|i| 10.0_f64.powi(i as i32 - 6)).collect();
    // Compute y = (S - W) x_true and b = (I - M) y in exact arithmetic.
    let mut y_true = vec![0.0_f64; n];
    for i in 0..n {
        let mut acc = ReproAcc::new();
        acc.add_prod(s_diag[i], x_true[i]);
        for j in i + 1..n {
            acc.add_prod(-w_cm[j * n + i], x_true[j]);
        }
        y_true[i] = acc.finalize();
    }
    let mut b = vec![0.0_f64; n];
    for i in 0..n {
        let mut acc = ReproAcc::new();
        acc.add(y_true[i]);
        for j in 0..i {
            acc.add_prod(-m_cm[j * n + i], y_true[j]);
        }
        b[i] = acc.finalize();
    }

    let mut work = TrsmWork::with_capacity(n, 4);
    trsm_dot2_colmajor_with_work(
        TriUpLo::Lower,
        TriDiag::Unit,
        TriTrans::NoTrans,
        TriSign::SubtractionFree,
        &m_cm,
        n,
        n,
        None,
        &mut b,
        1,
        n,
        &mut work,
    )
    .unwrap();
    trsm_dot2_colmajor_with_work(
        TriUpLo::Upper,
        TriDiag::NonUnit,
        TriTrans::NoTrans,
        TriSign::SubtractionFree,
        &w_cm,
        n,
        n,
        Some(&s_diag),
        &mut b,
        1,
        n,
        &mut work,
    )
    .unwrap();

    for (i, (&got, &want)) in b.iter().zip(&x_true).enumerate() {
        let rel = (got - want).abs() / want.abs();
        assert!(
            rel <= 16.0 * f64::EPSILON,
            "stiff row {i}: got={got:e} want={want:e} rel={rel:e}",
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_batched_sums_and_dots_match_repro_acc(
        len in 0usize..=45,
        seed in any::<u64>(),
    ) {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_f = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let exp = 1023u64 - 20 + ((s >> 40) % 41);
            let frac = s & ((1u64 << 52) - 1);
            let sign = ((s >> 63) & 1) << 63;
            f64::from_bits(sign | (exp << 52) | frac)
        };

        let x4: Vec<[f64; 4]> = (0..len).map(|_| core::array::from_fn(|_| next_f())).collect();
        let y4: Vec<[f64; 4]> = (0..len).map(|_| core::array::from_fn(|_| next_f())).collect();
        let x4p: Vec<[f64; 4]> = x4.iter().map(|v| v.map(f64::abs)).collect();
        let y4p: Vec<[f64; 4]> = y4.iter().map(|v| v.map(f64::abs)).collect();
        let xs: Vec<f64> = (0..len).map(|_| next_f()).collect();

        let s4 = sum2_batched_4(&x4);
        let sn4 = sum_nonneg_batched_4(&x4p);
        let d4 = dot2_batched_4(&x4, &y4);
        let dn4 = dot_nonneg_batched_4(&x4p, &y4p);
        let ds4 = dot2_scalar_batched_4(&xs, &y4);

        for lane in 0..4 {
            let mut ex_s = ReproAcc::new();
            let mut ex_sp = ReproAcc::new();
            let mut ex_d = ReproAcc::new();
            let mut ex_dp = ReproAcc::new();
            let mut ex_ds = ReproAcc::new();
            for ((((a, ap), b), bp), &s) in x4
                .iter()
                .zip(&x4p)
                .zip(&y4)
                .zip(&y4p)
                .zip(&xs)
            {
                ex_s.add(a[lane]);
                ex_sp.add(ap[lane]);
                ex_d.add_prod(a[lane], b[lane]);
                ex_dp.add_prod(ap[lane], bp[lane]);
                ex_ds.add_prod(s, b[lane]);
            }
            let ws = ex_s.finalize();
            let wsp = ex_sp.finalize();
            let wd = ex_d.finalize();
            let wdp = ex_dp.finalize();
            let wds = ex_ds.finalize();
            prop_assert!((s4[lane] - ws).abs() <= 4.0 * f64::EPSILON * ws.abs().max(1e-300));
            prop_assert!((sn4[lane] - wsp).abs() <= 2.0 * f64::EPSILON * wsp.max(1e-300));
            prop_assert!((d4[lane] - wd).abs() <= 4.0 * f64::EPSILON * wd.abs().max(1e-300));
            prop_assert!((dn4[lane] - wdp).abs() <= 2.0 * f64::EPSILON * wdp.max(1e-300));
            prop_assert!((ds4[lane] - wds).abs() <= 4.0 * f64::EPSILON * wds.abs().max(1e-300));
        }

        let x8: Vec<[f64; 8]> = (0..len).map(|_| core::array::from_fn(|_| next_f())).collect();
        let y8: Vec<[f64; 8]> = (0..len).map(|_| core::array::from_fn(|_| next_f())).collect();
        let x8p: Vec<[f64; 8]> = x8.iter().map(|v| v.map(f64::abs)).collect();
        let y8p: Vec<[f64; 8]> = y8.iter().map(|v| v.map(f64::abs)).collect();
        let s8 = sum2_batched_8(&x8);
        let sn8 = sum_nonneg_batched_8(&x8p);
        let d8 = dot2_batched_8(&x8, &y8);
        let dn8 = dot_nonneg_batched_8(&x8p, &y8p);
        let ds8 = dot2_scalar_batched_8(&xs, &y8);

        for lane in 0..8 {
            let mut ex_s = ReproAcc::new();
            let mut ex_sp = ReproAcc::new();
            let mut ex_d = ReproAcc::new();
            let mut ex_dp = ReproAcc::new();
            let mut ex_ds = ReproAcc::new();
            for ((((a, ap), b), bp), &s) in x8
                .iter()
                .zip(&x8p)
                .zip(&y8)
                .zip(&y8p)
                .zip(&xs)
            {
                ex_s.add(a[lane]);
                ex_sp.add(ap[lane]);
                ex_d.add_prod(a[lane], b[lane]);
                ex_dp.add_prod(ap[lane], bp[lane]);
                ex_ds.add_prod(s, b[lane]);
            }
            let ws = ex_s.finalize();
            let wsp = ex_sp.finalize();
            let wd = ex_d.finalize();
            let wdp = ex_dp.finalize();
            let wds = ex_ds.finalize();
            prop_assert!((s8[lane] - ws).abs() <= 4.0 * f64::EPSILON * ws.abs().max(1e-300));
            prop_assert!((sn8[lane] - wsp).abs() <= 2.0 * f64::EPSILON * wsp.max(1e-300));
            prop_assert!((d8[lane] - wd).abs() <= 4.0 * f64::EPSILON * wd.abs().max(1e-300));
            prop_assert!((dn8[lane] - wdp).abs() <= 2.0 * f64::EPSILON * wdp.max(1e-300));
            prop_assert!((ds8[lane] - wds).abs() <= 4.0 * f64::EPSILON * wds.abs().max(1e-300));
        }

        let xsp: Vec<f64> = xs.iter().map(|v| v.abs()).collect();
        let sn = sum_nonneg(&xsp);
        let mut ex_sp = ReproAcc::new();
        for &v in &xsp {
            ex_sp.add(v);
        }
        let wsp = ex_sp.finalize();
        prop_assert!((sn - wsp).abs() <= 2.0 * f64::EPSILON * wsp.max(1e-300));
    }

    #[test]
    fn prop_trsm_scalar_and_batched_agree_and_satisfy_residual(
        n in 1usize..=25,
        nrhs in 1usize..=6,
        uplo_b in any::<bool>(),
        unit_b in any::<bool>(),
        trans_b in any::<bool>(),
        sf_b in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let uplo = if uplo_b { TriUpLo::Lower } else { TriUpLo::Upper };
        let diag = if unit_b { TriDiag::Unit } else { TriDiag::NonUnit };
        let trans = if trans_b { TriTrans::Trans } else { TriTrans::NoTrans };
        let sign = if sf_b { TriSign::SubtractionFree } else { TriSign::Standard };

        let mut st = seed ^ 0xbf58_476d_1ce4_e5b9;
        let mut next_pos = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((st >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        let lda = n + 2;
        let ldb = n + 1;
        let mut a_cm = vec![0.0; n * lda];
        for j in 0..n {
            for i in 0..n {
                a_cm[j * lda + i] = next_pos() * (0.3 / n as f64);
            }
            a_cm[j * lda + j] = 1.5 + next_pos();
        }
        let mut b_cm = vec![0.0; nrhs * ldb];
        for r in 0..nrhs {
            for i in 0..n {
                b_cm[r * ldb + i] = 0.25 + next_pos();
            }
        }
        let b_orig = b_cm.clone();

        let mut work = TrsmWork::new();
        trsm_dot2_colmajor_with_work(
            uplo, diag, trans, sign, &a_cm, n, lda, None, &mut b_cm, nrhs, ldb, &mut work,
        ).unwrap();

        // Check nrhs=1 bit identity on column 0.
        let mut b0 = b_orig[..n].to_vec();
        trsm_dot2_colmajor(
            uplo, diag, trans, sign, &a_cm, n, lda, None, &mut b0, 1, n,
        ).unwrap();
        for (&got, &want) in b_cm[..n].iter().zip(&b0) {
            prop_assert_eq!(got.to_bits(), want.to_bits());
        }

        // Check residual ||op(T) X - B||_inf
        let off_sign = match sign {
            TriSign::Standard => 1.0,
            TriSign::SubtractionFree => -1.0,
        };
        for r in 0..nrhs {
            for i in 0..n {
                let mut acc = ReproAcc::new();
                let d = match diag {
                    TriDiag::Unit => 1.0,
                    TriDiag::NonUnit => a_cm[i * lda + i],
                };
                acc.add_prod(d, b_cm[r * ldb + i]);
                for j in 0..n {
                    let (row, col) = match trans {
                        TriTrans::NoTrans => (i, j),
                        TriTrans::Trans => (j, i),
                    };
                    let active = match uplo {
                        TriUpLo::Lower => row > col,
                        TriUpLo::Upper => row < col,
                    };
                    if active {
                        acc.add_prod(off_sign * a_cm[col * lda + row], b_cm[r * ldb + j]);
                    }
                }
                let rec = acc.finalize();
                let want = b_orig[r * ldb + i];
                prop_assert!((rec - want).abs() <= 64.0 * f64::EPSILON * want.abs().max(1.0));
            }
        }

        // Check batched 4 and batched 8 with replicated matrix match lane 0.
        let a4: Vec<[f64; 4]> = a_cm.iter().map(|&v| [v; 4]).collect();
        let mut b4: Vec<[f64; 4]> = b_orig.iter().map(|&v| [v; 4]).collect();
        trsm_dot2_batched_4_colmajor_with_work(
            uplo, diag, trans, sign, &a4, n, lda, None, &mut b4, nrhs, ldb, &mut work,
        ).unwrap();

        let a8: Vec<[f64; 8]> = a_cm.iter().map(|&v| [v; 8]).collect();
        let mut b8: Vec<[f64; 8]> = b_orig.iter().map(|&v| [v; 8]).collect();
        trsm_dot2_batched_8_colmajor_with_work(
            uplo, diag, trans, sign, &a8, n, lda, None, &mut b8, nrhs, ldb, &mut work,
        ).unwrap();

        for r in 0..nrhs {
            for i in 0..n {
                for (&v4, &v8) in b4[r * ldb + i].iter().zip(&b8[r * ldb + i][..4]) {
                    prop_assert_eq!(v4.to_bits(), v8.to_bits());
                }
                if trans == TriTrans::NoTrans {
                    prop_assert_eq!(b8[r * ldb + i][0].to_bits(), b_cm[r * ldb + i].to_bits());
                } else {
                    let diff = (b8[r * ldb + i][0] - b_cm[r * ldb + i]).abs();
                    prop_assert!(diff <= 16.0 * f64::EPSILON * b_cm[r * ldb + i].abs().max(1.0));
                }
            }
        }

        // Smoke check row/col sums on the same column-major matrix.
        let mut rs = vec![0.0; n];
        let mut cs = vec![0.0; n];
        let mut csn = vec![0.0; n];
        row_sums_colmajor(&a_cm, n, lda, n, &mut rs);
        col_sums_colmajor(&a_cm, n, lda, n, &mut cs);
        col_sums_nonneg_colmajor(&a_cm, n, lda, n, &mut csn);
        for (&c, &cn) in cs.iter().zip(&csn) {
            prop_assert!((c - cn).abs() <= 4.0 * f64::EPSILON * c.abs().max(1.0));
        }
    }
}

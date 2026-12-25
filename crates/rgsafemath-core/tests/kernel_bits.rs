// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Output bits of the public kernels, held as one digest per function.
//!
//! One changed output bit changes the digest, so these tables tie every architecture,
//! instruction set, feature set and compiler to the same results. The inputs come from
//! integer arithmetic and single IEEE-754 operations, so every target draws the same
//! ones.
//!
//! On a mismatch the test prints the rows it computed. Update a table only for an
//! intended change of a kernel, and state in the changelog that its output bits change.

use rgsafemath_core as rg;

/// A prime, so that every slice kernel also runs its tail.
const POINTS: usize = 2053;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A multiple of `2^-53` in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        const TWO_M53: f64 = f64::from_bits(0x3ca0_0000_0000_0000);
        (self.next() >> 11) as f64 * TWO_M53
    }
}

struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    /// NaN has no defined payload, so no input of these tables may produce one.
    fn push(&mut self, y: f64) {
        assert!(!y.is_nan(), "NaN output");
        self.0 = (self.0 ^ y.to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
        self.0 ^= self.0 >> 29;
    }

    fn extend(&mut self, ys: &[f64]) {
        ys.iter().for_each(|&y| self.push(y));
    }

    /// Every NaN counts as the same result.
    fn extend_with_nan(&mut self, ys: &[f64]) {
        for &y in ys {
            self.push(if y.is_nan() {
                f64::MIN_POSITIVE / 3.0
            } else {
                y
            });
        }
    }
}

/// Points of `[lo, hi]`. Every second one is uniform in value. The others are uniform in
/// bit pattern when both ends have the same sign, which reaches the small binades.
fn points(lo: f64, hi: f64) -> Vec<f64> {
    let mut rng = SplitMix64(lo.to_bits() ^ hi.to_bits().rotate_left(17));
    let (a, b) = (lo.to_bits(), hi.to_bits());
    let one_signed = (a ^ b) >> 63 == 0;
    let (first, count) = (a.min(b), a.abs_diff(b));
    (0..POINTS)
        .map(|i| {
            if one_signed && i % 2 == 1 {
                f64::from_bits(first + rng.next() % count)
            } else {
                (lo + (hi - lo) * rng.unit()).clamp(lo, hi)
            }
        })
        .collect()
}

/// Signed numbers with exponents from `-spread` to `spread`.
fn spread_vector(seed: u64, n: usize, spread: u64) -> Vec<f64> {
    let mut rng = SplitMix64(seed);
    (0..n)
        .map(|_| {
            let u = rng.next();
            let exponent = 1023 - spread + ((u >> 52) & 0x7ff) % (2 * spread + 1);
            f64::from_bits((u & 0x800f_ffff_ffff_ffff) | (exponent << 52))
        })
        .collect()
}

fn vector(seed: u64, n: usize) -> Vec<f64> {
    spread_vector(seed, n, 30)
}

/// A vector with `v[n - 1 - i] = sign * v[i]`.
///
/// For `sign = -1` its sum is zero, or the middle element if `n` is odd. The same
/// holds for the dot product of a vector with `sign = -1` and one with `sign = 1`. A
/// compensated kernel then returns mostly rounding errors, and these depend on the order
/// of its additions.
fn mirrored(seed: u64, n: usize, sign: f64) -> Vec<f64> {
    let mut v = spread_vector(seed, n, 100);
    for i in 0..n / 2 {
        v[n - 1 - i] = sign * v[i];
    }
    v
}

/// Row-major `rows x cols` matrix of [`mirrored`] rows.
fn mirrored_rows(seed: u64, rows: usize, cols: usize, sign: f64) -> Vec<f64> {
    (0..rows as u64)
        .flat_map(|i| mirrored(seed + i, cols, sign))
        .collect()
}

fn transposed(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows * cols)
        .map(|i| a[i % rows * cols + i / rows])
        .collect()
}

/// Symmetric matrix with the given diagonal and off-diagonal entries below
/// `coupling / 2` in magnitude.
fn symmetric(seed: u64, n: usize, coupling: f64, diagonal: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut rng = SplitMix64(seed);
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = diagonal(i);
        for j in 0..i {
            let v = coupling * (rng.unit() - 0.5);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    a
}

type Rows = Vec<(&'static str, u64)>;
/// Rows of coordinates.
type Points = [[f64; 3]];

fn assert_table(expected: &[(&str, u64)], actual: &Rows) {
    if expected != actual.as_slice() {
        println!();
        for (name, digest) in actual {
            let hex = format!("{digest:016x}");
            let groups: Vec<&str> = (0..4).map(|i| &hex[4 * i..4 * i + 4]).collect();
            println!("    (\"{name}\", 0x{}),", groups.join("_"));
        }
        let changed: Vec<&str> = actual
            .iter()
            .filter(|row| !expected.contains(row))
            .map(|row| row.0)
            .collect();
        panic!("output bits differ from the table: {changed:?}");
    }
}

type Scalar = fn(f64) -> f64;
type Slice = fn(&[f64], &mut [f64]);
/// Name of a kernel, the kernel, its slice version, and the intervals that cover its branches.
type Row = (&'static str, Scalar, Option<Slice>, &'static [(f64, f64)]);

const SCALAR_KERNELS: &[Row] = &[
    (
        "exp_certified",
        rg::exp_certified,
        Some(rg::exp_certified_slice),
        &[(-746.0, -1e-20), (1e-20, 709.7), (-1.0, 1.0)],
    ),
    (
        "expm1_certified",
        rg::expm1_certified,
        None,
        &[(-40.0, -1e-20), (1e-20, 709.7), (-1.0, 1.0)],
    ),
    (
        "ln_certified",
        rg::ln_certified,
        Some(rg::ln_certified_slice),
        &[(5e-324, 1.0), (1.0, f64::MAX), (0.5, 2.0)],
    ),
    (
        "ln_fast",
        rg::ln_fast,
        Some(rg::ln_fast_slice),
        &[(5e-324, 1.0), (1.0, f64::MAX), (0.5, 2.0)],
    ),
    ("ln_reduced", rg::ln_reduced, None, &[(1.0, 1.999_999)]),
    (
        "ln1p_certified",
        rg::ln1p_certified,
        None,
        &[(-0.999_999, -1e-20), (1e-300, f64::MAX), (-0.5, 1.0)],
    ),
    (
        "log2_certified",
        rg::log2_certified,
        None,
        &[(5e-324, 1.0), (1.0, f64::MAX), (0.5, 2.0)],
    ),
    (
        "log10_certified",
        rg::log10_certified,
        None,
        &[(5e-324, 1.0), (1.0, f64::MAX), (0.5, 2.0)],
    ),
    (
        "log1mexp",
        rg::log1mexp,
        None,
        &[(5e-324, 800.0), (0.01, 3.0)],
    ),
    (
        "log_sinh_positive",
        rg::log_sinh_positive,
        None,
        &[(5e-324, 1e308), (0.01, 30.0)],
    ),
    (
        "atan_certified",
        rg::atan_certified,
        None,
        &[(-1e300, -1e-300), (1e-300, 1e300), (-2.0, 2.0)],
    ),
    (
        "half_minus_atan_over_pi",
        rg::half_minus_atan_over_pi,
        None,
        &[(-1e300, -1e-300), (1e-300, 1e308), (-2.0, 2.0)],
    ),
    (
        "asin_certified",
        rg::asin_certified,
        None,
        &[(1e-300, 1.0), (-1.0, 1.0)],
    ),
    (
        "acos_certified",
        rg::acos_certified,
        None,
        &[(1e-300, 1.0), (-1.0, 1.0)],
    ),
    (
        "asinc_certified",
        rg::asinc_certified,
        None,
        &[(-0.999_999, 1.0)],
    ),
    (
        "asinc_deriv_certified",
        rg::asinc_deriv_certified,
        None,
        &[(-0.999_999, 1.0)],
    ),
    (
        "erf_certified",
        rg::erf_certified,
        None,
        &[(5e-324, 6.5), (-6.5, 6.5)],
    ),
    (
        "erfc_certified",
        rg::erfc_certified,
        None,
        &[(-7.0, -1e-20), (1e-20, 27.3), (-1.0, 1.0)],
    ),
    (
        "erfcx_certified",
        rg::erfcx_certified,
        Some(rg::erfcx_certified_slice),
        &[(-26.6, -1e-20), (1e-20, 1e300), (0.0, 30.0)],
    ),
    (
        "erfcx_deriv_certified",
        rg::erfcx_deriv_certified,
        Some(rg::erfcx_deriv_certified_slice),
        &[(-26.55, -1e-20), (1e-20, 1e161), (0.0, 30.0)],
    ),
    (
        "erfcx_deriv(x, erfcx(x))",
        |x| rg::erfcx_deriv(x, rg::erfcx_certified(x)),
        None,
        &[(-26.6, -1e-20), (1e-20, 1e165), (0.0, 30.0)],
    ),
    (
        "lambert_w0_certified",
        rg::lambert_w0_certified,
        None,
        &[
            (-0.367_879_441_171_442_3, -1e-300),
            (1e-300, f64::MAX),
            (0.0, 50.0),
        ],
    ),
    (
        "lambert_wm1_certified",
        rg::lambert_wm1_certified,
        None,
        &[(-0.367_879_441_171_442_3, -5e-324)],
    ),
    (
        "phi1_certified",
        rg::phi1_certified,
        Some(rg::phi1_certified_slice),
        &[(-800.0, -1e-20), (1e-20, 716.0), (-1.0, 1.0)],
    ),
    (
        "phi2_certified",
        rg::phi2_certified,
        Some(rg::phi2_certified_slice),
        &[(-1e20, -1e-20), (1e-20, 723.0), (-1.0, 1.0)],
    ),
    (
        "sinpi_certified",
        rg::sinpi_certified,
        Some(rg::sinpi_certified_slice),
        &[(-1e16, -1e-300), (1e-300, 1e16), (-3.0, 3.0)],
    ),
    (
        "cospi_certified",
        rg::cospi_certified,
        Some(rg::cospi_certified_slice),
        &[(-1e16, -1e-300), (1e-300, 1e16), (-3.0, 3.0)],
    ),
    (
        "sincospi_certified.0",
        |x| rg::sincospi_certified(x).0,
        None,
        &[(1e-300, 1e16), (-3.0, 3.0)],
    ),
    (
        "sincospi_certified.1",
        |x| rg::sincospi_certified(x).1,
        None,
        &[(1e-300, 1e16), (-3.0, 3.0)],
    ),
    (
        "sinhc_pair_certified.0",
        |x| rg::sinhc_pair_certified(x).0,
        None,
        &[(1e-20, 717.0), (-2.0, 2.0)],
    ),
    (
        "sinhc_pair_certified.1",
        |x| rg::sinhc_pair_certified(x).1,
        None,
        &[(1e-20, 717.0), (-2.0, 2.0)],
    ),
    (
        "log_add_exp_certified(x, 1/64)",
        |x| rg::log_add_exp_certified(x, 0.015_625),
        None,
        &[(-800.0, 800.0), (-2.0, 2.0)],
    ),
    (
        "log_add_exp_certified(x, -x)",
        |x| rg::log_add_exp_certified(x, -x),
        None,
        &[(1e-20, 400.0)],
    ),
    (
        "ln_gamma_certified",
        rg::ln_gamma_certified,
        None,
        &[(5e-324, 2.5e305), (0.01, 30.0), (-30.0, -5e-324)],
    ),
    (
        "normal_sf_certified",
        rg::normal_sf_certified,
        None,
        &[(-9.0, -1e-20), (1e-20, 39.0), (-2.0, 2.0)],
    ),
    (
        "normal_cdf_certified",
        rg::normal_cdf_certified,
        None,
        &[(-39.0, 9.0)],
    ),
    (
        "normal_pdf_certified",
        rg::normal_pdf_certified,
        None,
        &[(1e-20, 39.0), (-3.0, 3.0)],
    ),
    (
        "normal_quantile_certified",
        rg::normal_quantile_certified,
        None,
        &[(5e-324, 0.5), (0.5, 1.0), (0.0, 1.0)],
    ),
    (
        "normal_isf_certified",
        rg::normal_isf_certified,
        None,
        &[(5e-324, 1.0)],
    ),
];

const SCALAR_BITS: &[(&str, u64)] = &[
    ("exp_certified", 0xe8db_996e_f0c2_9335),
    ("expm1_certified", 0x4df8_73ad_e21c_30cc),
    ("ln_certified", 0xa11a_d9d2_770f_6cfd),
    ("ln_fast", 0xc535_c00b_ee05_3bc6),
    ("ln_reduced", 0x04cf_015b_be2f_f17d),
    ("ln1p_certified", 0xbd32_cb65_9d1a_902b),
    ("log2_certified", 0xcc04_20fb_25db_ac57),
    ("log10_certified", 0x1c73_c9dd_a8d7_2fb3),
    ("log1mexp", 0xece2_e275_8670_061a),
    ("log_sinh_positive", 0xcb1b_ebeb_52e1_1820),
    ("atan_certified", 0xcf8b_792b_c317_c91e),
    ("half_minus_atan_over_pi", 0xef7c_5057_8e40_7518),
    ("asin_certified", 0x4201_87de_920f_e740),
    ("acos_certified", 0x869c_4531_5165_924a),
    ("asinc_certified", 0x40d6_c35a_02c9_e27c),
    ("asinc_deriv_certified", 0x457f_cd79_5484_c78f),
    ("erf_certified", 0xef48_cefc_0851_60b1),
    ("erfc_certified", 0x2867_9ee6_5019_1582),
    ("erfcx_certified", 0x7b84_4946_d1ee_8016),
    ("erfcx_deriv_certified", 0x1544_482f_f903_a14d),
    ("erfcx_deriv(x, erfcx(x))", 0xa7d8_7b0b_bb0b_65f5),
    ("lambert_w0_certified", 0x6d9c_637a_916d_d70c),
    ("lambert_wm1_certified", 0xb8e7_b515_8a2b_cf1b),
    ("phi1_certified", 0x2281_52e8_b657_7d0c),
    ("phi2_certified", 0x92d5_7eee_5368_59ef),
    ("sinpi_certified", 0xa1f2_cd0d_531a_b127),
    ("cospi_certified", 0xa124_7725_aa06_29b7),
    ("sincospi_certified.0", 0xeaa9_79a1_f1be_88ff),
    ("sincospi_certified.1", 0xae28_4520_c105_5813),
    ("sinhc_pair_certified.0", 0x51e0_532e_c90a_e63f),
    ("sinhc_pair_certified.1", 0x577f_d270_dbc9_bb28),
    ("log_add_exp_certified(x, 1/64)", 0xb96a_bc28_dfa2_d3cc),
    ("log_add_exp_certified(x, -x)", 0x5f8b_c24d_5690_ed5a),
    ("ln_gamma_certified", 0x6422_48db_ff8d_9d4a),
    ("normal_sf_certified", 0x64e2_a432_80dd_8d99),
    ("normal_cdf_certified", 0xb264_25c9_5bbc_9179),
    ("normal_pdf_certified", 0x71d4_c47f_5471_23a9),
    ("normal_quantile_certified", 0x79bd_058c_092b_1ff6),
    ("normal_isf_certified", 0xb5bb_ed75_8eb5_b03a),
];

#[test]
fn scalar_kernels_return_the_recorded_bits() {
    let mut rows = Rows::new();
    for &(name, kernel, slice, ranges) in SCALAR_KERNELS {
        let (mut scalar, mut batched) = (Digest::new(), Digest::new());
        for &(lo, hi) in ranges {
            let xs = points(lo, hi);
            xs.iter().for_each(|&x| scalar.push(kernel(x)));
            if let Some(slice) = slice {
                let mut out = vec![0.0; xs.len()];
                slice(&xs, &mut out);
                batched.extend(&out);
            }
        }
        if slice.is_some() {
            assert_eq!(scalar.0, batched.0, "{name}: slice and scalar bits differ");
        }
        rows.push((name, scalar.0));
    }
    assert_table(SCALAR_BITS, &rows);
}

/// Both signs of every power of two and of the numbers next to it, of 1.5 times each power, of
/// the multiples of 1/64 up to 40 and the numbers next to them, and of infinity and NaN.
///
/// Zeros, poles, exact results and the limits between two algorithms lie at such numbers.
fn edges() -> Vec<f64> {
    let mut xs = vec![f64::INFINITY, f64::NAN];
    for exponent in 0..0x7ff_u64 {
        for fraction in [0, 1, 1 << 51, (1 << 52) - 1] {
            xs.push(f64::from_bits(exponent << 52 | fraction));
        }
    }
    for k in 1..=40 * 64 {
        let x = f64::from(k) / 64.0;
        xs.extend([x.next_down(), x, x.next_up()]);
    }
    xs.iter().flat_map(|&x| [x, -x]).collect()
}

const EDGE_BITS: &[(&str, u64)] = &[
    ("exp_certified", 0x9d1f_99e9_7330_a696),
    ("expm1_certified", 0x8ae9_a201_8fa5_eb82),
    ("ln_certified", 0x3715_479d_1af2_7bbe),
    ("ln_fast", 0xd2e5_a1f0_95f3_7eea),
    ("ln_reduced", 0x3715_479d_1af2_7bbe),
    ("ln1p_certified", 0x7c82_ecb8_9932_9e2e),
    ("log2_certified", 0xae5a_0999_6fb8_45a6),
    ("log10_certified", 0x8a72_5081_ef85_ffa2),
    ("log1mexp", 0x4495_46c0_58b0_4f29),
    ("log_sinh_positive", 0xdfa9_1242_fc53_3d3f),
    ("atan_certified", 0x9c26_6544_8bed_90f4),
    ("half_minus_atan_over_pi", 0xa850_fb74_d130_30ab),
    ("asin_certified", 0x5f78_e15e_0044_8c17),
    ("acos_certified", 0xdf18_fbfd_78a0_c630),
    ("asinc_certified", 0x1541_f6fd_8ddd_ac47),
    ("asinc_deriv_certified", 0x14df_5aa6_62f7_2e56),
    ("erf_certified", 0x2f31_b3c8_bec2_6792),
    ("erfc_certified", 0x0121_abb0_1589_ec49),
    ("erfcx_certified", 0xa1f9_25fd_d028_ab6f),
    ("erfcx_deriv_certified", 0xd49b_0a9e_4255_5936),
    ("erfcx_deriv(x, erfcx(x))", 0xdbea_94fc_acd2_44d5),
    ("lambert_w0_certified", 0x55b2_bf7a_9832_c6df),
    ("lambert_wm1_certified", 0xfd8a_4e25_4f81_4c93),
    ("phi1_certified", 0x0cf9_5c96_fd3f_fcde),
    ("phi2_certified", 0xcf09_7386_3d5d_65df),
    ("sinpi_certified", 0x7788_6689_b674_bca5),
    ("cospi_certified", 0x6f4d_65a6_c515_3631),
    ("sincospi_certified.0", 0x7788_6689_b674_bca5),
    ("sincospi_certified.1", 0x6f4d_65a6_c515_3631),
    ("sinhc_pair_certified.0", 0xfe40_16f0_b579_e071),
    ("sinhc_pair_certified.1", 0x4a8e_5e16_17b4_30b4),
    ("log_add_exp_certified(x, 1/64)", 0x2280_81ff_ca13_358c),
    ("log_add_exp_certified(x, -x)", 0x16e3_d808_2f2f_201d),
    ("ln_gamma_certified", 0x838e_4b3e_7e9f_1637),
    ("normal_sf_certified", 0x047c_f668_ab56_fe2d),
    ("normal_cdf_certified", 0xa8ba_a8b1_ff6c_eb33),
    ("normal_pdf_certified", 0xc06a_47e0_fbe3_4ab8),
    ("normal_quantile_certified", 0xb873_ba97_491c_5925),
    ("normal_isf_certified", 0x135a_e030_a479_b591),
];

#[test]
fn scalar_kernels_return_the_recorded_bits_at_the_edges() {
    let xs = edges();
    let mut rows = Rows::new();
    for &(name, kernel, slice, _) in SCALAR_KERNELS {
        let ys: Vec<f64> = xs.iter().map(|&x| kernel(x)).collect();
        if let Some(slice) = slice {
            let mut out = vec![0.0; xs.len()];
            slice(&xs, &mut out);
            for ((x, y), z) in xs.iter().zip(&ys).zip(&out) {
                let same = y.to_bits() == z.to_bits() || y.is_nan() && z.is_nan();
                assert!(same, "{name}({x:e}): scalar {y:e}, slice {z:e}");
            }
        }
        let mut digest = Digest::new();
        digest.extend_with_nan(&ys);
        rows.push((name, digest.0));
    }
    assert_table(EDGE_BITS, &rows);
}

const REDUCTION_BITS: &[(&str, u64)] = &[
    ("sum2", 0x19dd_060b_303f_4e5f),
    ("dot2", 0xb0ff_610f_a8dd_95a3),
    ("sum_k(3)", 0x21f8_e396_3f9c_dcf8),
    ("dot_k(3)", 0xf003_be2e_c57c_6b25),
    ("repro_sum", 0x8681_fefa_67e8_45c6),
    ("repro_dot", 0x3b9e_d6b5_c749_e80a),
    ("exact_dot_f64", 0x3b9e_d6b5_c749_e80a),
    ("Interval::dot_enclosure", 0x527e_575c_32f9_1620),
    ("blue_norm2", 0xc115_bdc4_3872_e572),
    ("fab_sum", 0x832e_4c31_a2c1_17c8),
    ("fast_acc_sum", 0x8681_fefa_67e8_45c6),
    ("one_minus_sum", 0x0ce7_2c5c_078f_d716),
    ("log_sum_exp_certified", 0x313a_605d_2354_d8d6),
    ("welford_stats", 0x5682_e0bc_f851_c202),
    ("comp_horner", 0x2641_f041_d639_d53f),
    ("comp_clenshaw", 0x3343_9bc1_dd1e_a28a),
    ("angle_rad", 0x74fe_8236_537b_eed5),
    ("atan2_certified", 0x1d7e_4f45_c9bc_f7af),
    ("robust_complex_div", 0x4f0f_2da6_74d7_f6b7),
    ("safe_givens", 0x020b_2857_a242_fef2),
    ("solve_quadratic_real", 0x4f30_836f_0058_1174),
    ("kahan_triangle_area", 0x4e05_4ff0_76d4_1a38),
];

/// Digest of `f` over vectors of every length up to 67 and two longer ones.
fn over_lengths(mut f: impl FnMut(&[f64], &[f64], &mut Digest)) -> u64 {
    let mut digest = Digest::new();
    for n in (1..=67).chain([255, 1000]) {
        let (s, t) = (n as u64, 1 << 20 | n as u64);
        f(&vector(s, n), &vector(t, n), &mut digest);
        f(&mirrored(s, n, -1.0), &mirrored(t, n, 1.0), &mut digest);
    }
    digest.0
}

/// Digest of `f` over triples of scalars.
fn over_triples(mut f: impl FnMut(f64, f64, f64, &mut Digest)) -> u64 {
    let mut digest = Digest::new();
    for &[a, b, c] in vector(77, 3 * POINTS).as_chunks().0 {
        f(a, b, c, &mut digest);
    }
    digest.0
}

#[test]
fn reductions_return_the_recorded_bits() {
    let mut rows = Rows::new();
    let mut row = |name, digest| rows.push((name, digest));

    row("sum2", over_lengths(|x, _, d| d.push(rg::sum2(x))));
    row("dot2", over_lengths(|x, y, d| d.push(rg::dot2(x, y))));
    row("sum_k(3)", over_lengths(|x, _, d| d.push(rg::sum_k(x, 3))));
    row(
        "dot_k(3)",
        over_lengths(|x, y, d| d.push(rg::dot_k(x, y, 3))),
    );
    row(
        "repro_sum",
        over_lengths(|x, _, d| d.push(rg::repro_sum(x))),
    );
    row(
        "repro_dot",
        over_lengths(|x, y, d| d.push(rg::repro_dot(x, y))),
    );
    row(
        "exact_dot_f64",
        over_lengths(|x, y, d| d.push(rg::exact_dot_f64(x, y))),
    );
    row(
        "Interval::dot_enclosure",
        over_lengths(|x, y, d| {
            let v = rg::Interval::dot_enclosure(x, y);
            d.extend(&[v.lo, v.hi]);
        }),
    );
    row(
        "blue_norm2",
        over_lengths(|x, _, d| d.push(rg::blue_norm2(x))),
    );
    row(
        "fab_sum",
        over_lengths(|x, _, d| d.push(rg::fab_sum(x, 32))),
    );
    row(
        "fast_acc_sum",
        over_lengths(|x, _, d| d.push(rg::fast_acc_sum(x))),
    );
    row(
        "one_minus_sum",
        over_lengths(|x, _, d| d.push(rg::one_minus_sum(x))),
    );
    row(
        "log_sum_exp_certified",
        over_lengths(|x, _, d| d.push(rg::log_sum_exp_certified(x))),
    );
    row(
        "welford_stats",
        over_lengths(|x, _, d| {
            let stats = rg::welford_stats(x);
            d.extend(&[stats.mean, stats.m2]);
        }),
    );
    row(
        "comp_horner",
        over_lengths(|x, _, d| d.push(rg::comp_horner(x, 0.7))),
    );
    row(
        "comp_clenshaw",
        over_lengths(|x, _, d| {
            let (value, bound) = rg::comp_clenshaw(x, 0.7);
            d.extend(&[value, bound]);
        }),
    );
    row(
        "angle_rad",
        over_lengths(|x, y, d| d.push(rg::angle_rad(x, y))),
    );
    row(
        "atan2_certified",
        over_triples(|y, x, _, d| d.push(rg::atan2_certified(y, x))),
    );
    row(
        "robust_complex_div",
        over_triples(|a, b, c, d| {
            let (re, im) = rg::robust_complex_div(a, b, c, -a);
            d.extend(&[re, im]);
        }),
    );
    row(
        "safe_givens",
        over_triples(|f, g, _, d| {
            let (c, s, r) = rg::safe_givens(f, g);
            d.extend(&[c, s, r]);
        }),
    );
    row(
        "solve_quadratic_real",
        over_triples(|a, b, c, d| {
            if let Some((x1, x2)) = rg::solve_quadratic_real(a, b, c) {
                d.extend(&[x1, x2]);
            }
        }),
    );
    row(
        "kahan_triangle_area",
        over_triples(|a, b, _, d| {
            let (a, b) = (a.abs(), b.abs());
            d.push(rg::kahan_triangle_area(a, b, a.max(b)));
        }),
    );

    assert_table(REDUCTION_BITS, &rows);
}

const MATRIX_BITS: &[(&str, u64)] = &[
    ("gemv_dot2", 0x659d_7064_1a78_718f),
    ("gemv_dot2_colmajor", 0x7b79_f9a3_5fef_e8bd),
    ("gemm_dot2", 0x7a11_f256_dfe4_4dea),
    ("gemm_dot2_colmajor", 0x0c51_2bd5_c83d_551c),
    ("exact_gemm_dispatch", 0x453b_f309_af6a_5839),
    ("gemm_exact_residual", 0x4428_0122_db86_808d),
    ("ozaki2_gemm", 0x3a21_b13f_6453_2f52),
    ("csr_dot2_residual", 0xaed9_5424_1bd0_da6f),
    ("mgs2_reorthogonalize", 0x1148_9d61_4738_1ce0),
    ("subspace_angles_rad", 0xdf30_c2ed_d62d_ec25),
    ("ruiz_equilibrate", 0x69d7_093f_a39c_5bb4),
    ("spd_solve_refine_colmajor", 0xfddc_33f6_a7ed_c863),
    ("goal_cert_pcg_refine_colmajor", 0x30ba_5cbf_58ab_724e),
    ("ogita_aishima_sygev_refine_colmajor", 0x00ea_c112_128d_3d67),
    ("spd_factor", 0x64d9_94e0_d913_3a43),
];

#[test]
fn matrix_kernels_return_the_recorded_bits() {
    let mut rows = Rows::new();
    let mut row = |name, outputs: &[&[f64]]| {
        let mut digest = Digest::new();
        outputs.iter().for_each(|ys| digest.extend(ys));
        rows.push((name, digest.0));
    };

    // Sizes that leave a tail on every vector loop. `k` is odd, so each inner product
    // cancels to its middle term.
    let (m, k, n) = (13, 37, 11);
    let (a, b_cm) = (mirrored_rows(5, m, k, -1.0), mirrored_rows(50, n, k, 1.0));
    let (a_cm, b) = (transposed(&a, m, k), transposed(&b_cm, n, k));
    let c = vector(7, m * n);
    let filled = |f: &dyn Fn(&mut [f64])| {
        let mut out = vec![0.0; m * n];
        f(&mut out);
        out
    };
    row(
        "gemv_dot2",
        &[&filled(&|out| {
            rg::gemv_dot2(&a, m, k, &b_cm[..k], &mut out[..m])
        })],
    );
    row(
        "gemv_dot2_colmajor",
        &[&filled(&|out| {
            rg::gemv_dot2_colmajor(&a_cm, m, k, &b_cm[..k], &mut out[..m])
        })],
    );
    row(
        "gemm_dot2",
        &[&filled(&|out| rg::gemm_dot2(&a, &b, m, k, n, out))],
    );
    row(
        "gemm_dot2_colmajor",
        &[&filled(&|out| {
            rg::gemm_dot2_colmajor(&a_cm, &b_cm, m, k, n, out)
        })],
    );
    row(
        "exact_gemm_dispatch",
        &[
            &rg::exact_gemm_dispatch(&a, &b, m, k, n, rg::ExactGemmSelect::Auto)
                .expect("finite inputs"),
        ],
    );
    row(
        "gemm_exact_residual",
        &[&filled(&|out| {
            rg::gemm_exact_residual(&a, &b, &c, m, k, n, out).expect("finite inputs")
        })],
    );
    let ozaki = rg::ozaki2_gemm(&a, &b, m, k, n, rg::OzakiMode::Certified);
    row(
        "ozaki2_gemm",
        &[&ozaki.value, &ozaki.abs_bound.expect("certified mode")],
    );
    let indptr: Vec<usize> = (0..=m).map(|i| i * k).collect();
    let indices: Vec<usize> = (0..m * k).map(|i| i % k).collect();
    let mut sizes = vec![0.0; m * n];
    let residual = filled(&|out| {
        rg::csr_dot2_residual(&indptr, &indices, &a, &b, &c, m, n, out, None);
    });
    rg::csr_dot2_residual(
        &indptr,
        &indices,
        &a,
        &b,
        &c,
        m,
        n,
        &mut vec![0.0; m * n],
        Some(&mut sizes),
    );
    row("csr_dot2_residual", &[&residual, &sizes]);

    let mut basis = vector(8, k * m);
    let rank = rg::mgs2_reorthogonalize(&mut basis, k, m);
    assert_eq!(rank, m);
    row("mgs2_reorthogonalize", &[&basis]);
    let mut other = vector(9, k * 3);
    rg::mgs2_reorthogonalize(&mut other, k, 3);
    row(
        "subspace_angles_rad",
        &[&rg::subspace_angles_rad(&basis, &other, k, m, 3)],
    );
    let mut scaled = c.clone();
    let (dr, dc) = rg::ruiz_equilibrate(&mut scaled, m, n, 20, 1e-12);
    row("ruiz_equilibrate", &[&scaled, &dr, &dc]);

    // One symmetric definite system with `n` unknowns and 3 right-hand sides.
    let spd = symmetric(10, n, 0.5, |i| 4.0 + i as f64);
    let rhs: Vec<f64> = vector(11, 3 * n).iter().map(|v| v.abs().sqrt()).collect();
    let mut x = vec![0.0; 3 * n];
    let (steps, backward) =
        rg::spd_solve_refine_colmajor(&spd, &rhs, &mut x, n, 3, 3, 0.0).expect("definite matrix");
    row(
        "spd_solve_refine_colmajor",
        &[&x, &[steps as f64, backward]],
    );

    let noise = vec![0.25; n];
    let jacobi: Vec<f64> = (0..n * n)
        .map(|i| if i % (n + 1) == 0 { spd[i].sqrt() } else { 0.0 })
        .collect();
    let refined = rg::goal_cert_pcg_refine_colmajor(
        &spd,
        &noise,
        &jacobi,
        &rhs,
        &[1e10, 1e10],
        1e-8,
        1e-8,
        40,
        n,
        3,
    )
    .expect("definite matrix");
    let bounds = &refined.bounds;
    row(
        "goal_cert_pcg_refine_colmajor",
        &[
            &bounds.mean_center,
            &bounds.mean_half_width,
            &bounds.var_lo,
            &bounds.var_hi,
            &bounds.residual,
            &bounds.u_diag,
            &[refined.rounds_used as f64],
        ],
    );

    let stiffness = symmetric(12, n, 1e-3, |i| 1.0 + i as f64);
    let overlap = symmetric(13, n, 1e-3, |_| 1.0);
    let mut vectors = symmetric(0, n, 0.0, |_| 1.0);
    let mut values = vec![0.0; n];
    rg::ogita_aishima_sygev_refine_colmajor(
        &stiffness,
        &overlap,
        &mut vectors,
        &mut values,
        n,
        4,
        1e-14,
    )
    .expect("definite overlap");
    row("ogita_aishima_sygev_refine_colmajor", &[&vectors, &values]);

    let factor = rg::SpdFactor::factor_with_shift(&spd[..], n, rg::StorageOrder::ColMajor, 0.25)
        .expect("definite matrix");
    let mut x = rhs.clone();
    factor
        .solve(&mut x, 3, rg::StorageOrder::ColMajor)
        .expect("finite solution");
    row(
        "spd_factor",
        &[
            &factor.lower(rg::StorageOrder::ColMajor),
            &x,
            &factor.inverse().expect("finite inverse"),
            &[factor.log_det(), factor.cond_one_norm()],
        ],
    );

    assert_table(MATRIX_BITS, &rows);
}

/// Digest of `f` on boxes of arguments, one for each branch of its algorithm.
fn box_digest<const N: usize, const M: usize>(
    boxes: &[[(f64, f64); N]],
    f: impl Fn([f64; N]) -> [f64; M],
) -> u64 {
    let mut digest = Digest::new();
    for ranges in boxes {
        // The rotation pairs different points of two equal ranges.
        let mut columns: [_; N] = std::array::from_fn(|k| {
            let mut column = points(ranges[k].0, ranges[k].1);
            column.rotate_left(k);
            column.into_iter()
        });
        for _ in 0..POINTS {
            digest.extend(&f(columns.each_mut().map(|column| column.next().unwrap())));
        }
    }
    digest.0
}

#[test]
fn functions_of_several_arguments_return_the_recorded_bits() {
    let mut rows = Rows::new();
    let boxes = [
        [(1e-300, 1.0), (1e-300, 1.0)],
        [(1e-3, 20.0), (1e-3, 20.0)],
        [(0.5, 1e5), (10.0, 1e30)],
    ];
    let digest = box_digest(&boxes, |[a, b]| [rg::ln_beta_certified(a, b)]);
    rows.push(("ln_beta_certified", digest));

    // The third argument is the ratio of x to the mean a / (a + b).
    let boxes = [
        [(1e-3, 8.0), (1e-3, 8.0), (0.01, 2.0)],
        [(0.5, 16.0), (8.0, 1e3), (0.1, 4.0)],
        [(8.0, 1e3), (8.0, 1e3), (0.5, 1.5)],
        [(1e3, 1e9), (1e3, 1e9), (0.999, 1.001)],
    ];
    let digest = box_digest(&boxes, |[a, b, ratio]| {
        let x = (a / (a + b) * ratio).min(1.0);
        rg::beta_inc_certified(a, b, x, 1.0 - x).into()
    });
    rows.push(("beta_inc_certified", digest));

    let boxes = [
        [(1e-3, 8.0), (1e-3, 8.0), (1e-3, 0.5)],
        [(0.5, 1e3), (0.5, 1e3), (1e-300, 0.5)],
        [(1e3, 1e9), (1e3, 1e9), (1e-3, 0.5)],
        [(1e-300, 1e-3), (1e-300, 1.0), (1e-300, 0.5)],
    ];
    let digest = box_digest(&boxes, |[a, b, p]| {
        rg::beta_quantile_certified(a, b, p, 1.0 - p).into()
    });
    rows.push(("beta_quantile_certified", digest));

    let boxes = [[(1e-3, 8.0), (1e-3, 3.0)], [(1e-3, 12.0), (3.0, 40.0)]];
    let digest = box_digest(&boxes, |[a, x]| rg::gamma_inc_certified(a, x).into());
    rows.push(("gamma_inc_certified(a, x)", digest));
    let boxes = [[(8.0, 1e3), (0.5, 1.5)], [(1e3, 1e9), (0.999, 1.001)]];
    let digest = box_digest(&boxes, |[a, ratio]| {
        rg::gamma_inc_certified(a, a * ratio).into()
    });
    rows.push(("gamma_inc_certified(a, a r)", digest));

    let boxes = [
        [(-6.0, 6.0), (0.05, 30.0)],
        [(1.0, 1e5), (0.01, 10.0)],
        [(-40.0, 40.0), (30.0, 1e12)],
    ];
    let digest = box_digest(&boxes, |[t, nu]| [rg::student_t_sf_certified(t, nu)]);
    rows.push(("student_t_sf_certified", digest));
    let digest = box_digest(&boxes, |[t, nu]| [rg::student_t_cdf_certified(t, nu)]);
    rows.push(("student_t_cdf_certified", digest));

    let boxes = [
        [(1e-3, 0.999), (0.5, 30.0)],
        [(1e-300, 0.5), (0.5, 30.0)],
        [(1e-300, 0.5), (30.0, 1e12)],
    ];
    let digest = box_digest(&boxes, |[p, nu]| [rg::student_t_quantile_certified(p, nu)]);
    rows.push(("student_t_quantile_certified", digest));

    let (mut weights, mut sums) = (Digest::new(), Digest::new());
    for n in 2..40 {
        weights.extend(&rg::simpson_weights_certified(n, -0.1, 0.7).expect("weights"));
        sums.push(rg::simpson_sum_certified(&vector(n as u64, n + 1), 0.1).expect("sum"));
    }
    rows.push(("simpson_weights_certified", weights.0));
    rows.push(("simpson_sum_certified", sums.0));

    const BITS: &[(&str, u64)] = &[
        ("ln_beta_certified", 0xa37c_084f_7f32_7c6a),
        ("beta_inc_certified", 0x5669_1234_5f2c_826d),
        ("beta_quantile_certified", 0x2dbc_60dc_6869_c93e),
        ("gamma_inc_certified(a, x)", 0x5161_31c5_0987_0b04),
        ("gamma_inc_certified(a, a r)", 0x33bc_a4c3_c3ab_6910),
        ("student_t_sf_certified", 0xd7e1_8e0d_268e_fc7a),
        ("student_t_cdf_certified", 0xa532_69f6_ca96_272f),
        ("student_t_quantile_certified", 0xc3fd_b420_ba9a_32f9),
        ("simpson_weights_certified", 0x86d9_d29e_6db0_751e),
        ("simpson_sum_certified", 0xc390_03c5_ea74_6741),
    ];
    assert_table(BITS, &rows);
}

/// Digest of `f` over all combinations of `N` numbers from every part of the range, with both
/// signs, zeros, infinities and NaN.
fn over_corners<const N: usize, const M: usize>(f: impl Fn([f64; N]) -> [f64; M]) -> u64 {
    let power = |k: i64| f64::from_bits(((1023 + k) as u64) << 52);
    let sizes = [
        0.0,
        5e-324,
        f64::MIN_POSITIVE,
        power(-600),
        power(-53),
        0.5_f64.next_down(),
        0.5,
        1.0,
        1.0_f64.next_up(),
        3.0,
        8.0,
        power(53),
        power(600),
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
    ];
    let values: Vec<f64> = sizes.iter().flat_map(|&x| [x, -x]).collect();
    let mut digest = Digest::new();
    for index in 0..values.len().pow(N as u32) {
        let x = core::array::from_fn(|i| values[index / values.len().pow(i as u32) % values.len()]);
        digest.extend_with_nan(&f(x));
    }
    digest.0
}

#[test]
fn functions_of_several_arguments_return_the_recorded_bits_at_the_corners() {
    let rows = vec![
        (
            "atan2_certified",
            over_corners(|[y, x]| [rg::atan2_certified(y, x)]),
        ),
        (
            "log_add_exp_certified",
            over_corners(|[a, b]| [rg::log_add_exp_certified(a, b)]),
        ),
        (
            "ln_beta_certified",
            over_corners(|[a, b]| [rg::ln_beta_certified(a, b)]),
        ),
        (
            "gamma_inc_certified",
            over_corners(|[a, x]| rg::gamma_inc_certified(a, x).into()),
        ),
        (
            "student_t_sf_certified",
            over_corners(|[t, nu]| [rg::student_t_sf_certified(t, nu)]),
        ),
        (
            "student_t_quantile_certified",
            over_corners(|[p, nu]| [rg::student_t_quantile_certified(p, nu)]),
        ),
        (
            "beta_inc_certified",
            over_corners(|[a, b, x]| rg::beta_inc_certified(a, b, x, 1.0 - x).into()),
        ),
        (
            "beta_quantile_certified",
            over_corners(|[a, b, p]| rg::beta_quantile_certified(a, b, p, 1.0 - p).into()),
        ),
        ("two_sum", over_corners(|[a, b]| rg::two_sum(a, b).into())),
        ("two_prod", over_corners(|[a, b]| rg::two_prod(a, b).into())),
        (
            "two_prod_fma",
            over_corners(|[a, b]| rg::two_prod_fma(a, b).into()),
        ),
        (
            "exact_fma_ro",
            over_corners(|[a, b, c]| [rg::exact_fma_ro(a, b, c)]),
        ),
        (
            "comp_horner",
            over_corners(|[a, b, x]| [rg::comp_horner(&[a, b, a], x)]),
        ),
        (
            "comp_clenshaw",
            over_corners(|[a, b, x]| [rg::comp_clenshaw(&[a, b, a], x).0]),
        ),
        (
            "solve_quadratic_real",
            over_corners(|[a, b, c]| {
                rg::solve_quadratic_real(a, b, c).map_or([f64::NAN; 2], Into::into)
            }),
        ),
        (
            "kahan_triangle_area",
            over_corners(|[a, b, c]| [rg::kahan_triangle_area(a, b, c)]),
        ),
        (
            "robust_complex_div",
            over_corners(|[a, b, c]| rg::robust_complex_div(a, b, c, a).into()),
        ),
        (
            "safe_givens",
            over_corners(|[f, g]| rg::safe_givens(f, g).into()),
        ),
    ];
    const BITS: &[(&str, u64)] = &[
        ("atan2_certified", 0x0a77_513a_d742_9e2f),
        ("log_add_exp_certified", 0x1aa3_beac_d1c3_0682),
        ("ln_beta_certified", 0xe398_d85f_3612_8f3f),
        ("gamma_inc_certified", 0xb330_130e_c122_7beb),
        ("student_t_sf_certified", 0xd532_024c_3ff4_029d),
        ("student_t_quantile_certified", 0xa6f4_52ec_0c69_25ee),
        ("beta_inc_certified", 0x8ff1_8756_8553_2b30),
        ("beta_quantile_certified", 0xc9d2_c35d_4eb5_3cac),
        ("two_sum", 0x1093_ff25_732c_0d38),
        ("two_prod", 0xaf1a_900a_9750_8274),
        ("two_prod_fma", 0xaf1a_900a_9750_8274),
        ("exact_fma_ro", 0x0478_4c7c_9be9_9b72),
        ("comp_horner", 0xa298_9a60_cf03_1bdf),
        ("comp_clenshaw", 0x033d_8b0a_144c_cdae),
        ("solve_quadratic_real", 0x7105_1034_fecd_6f7f),
        ("kahan_triangle_area", 0xf259_1892_2a2a_c6d8),
        ("robust_complex_div", 0x9f45_82d0_a4dd_a01e),
        ("safe_givens", 0xae5d_644c_3598_e3be),
    ];
    assert_table(BITS, &rows);
}

/// Digest of `f` over pairs of frames with weights. In every second pair, row `n - 1 - i`
/// cancels row `i` in the sums of the products that have an odd number of `a` or `w`.
fn over_frames(f: impl Fn(&Points, &Points, &[f64], &mut Digest)) -> u64 {
    let mut digest = Digest::new();
    for n in (1..=67).chain([255, 1000]) {
        let s = 16 * n as u64;
        let rows = |columns: [Vec<f64>; 3]| -> Vec<[f64; 3]> {
            (0..n)
                .map(|i| [columns[0][i], columns[1][i], columns[2][i]])
                .collect()
        };
        let a = rows([1, 2, 3].map(|k| spread_vector(s + k, n, 4)));
        let b = rows([4, 5, 6].map(|k| spread_vector(s + k, n, 4)));
        f(&a, &b, &vector(s + 7, n), &mut digest);
        let a = rows([1, 2, 3].map(|k| mirrored(s + k, n, -1.0)));
        let b = rows([4, 5, 6].map(|k| mirrored(s + k, n, 1.0)));
        f(&a, &b, &mirrored(s + 7, n, 1.0), &mut digest);
        f(&b, &a, &mirrored(s + 7, n, -1.0), &mut digest);
    }
    digest.0
}

#[test]
fn frame_kernels_return_the_recorded_bits() {
    use rg::frameops::*;
    let (ca, cb) = ([0.5, -1.25, 0.1], [3.7, 0.2, -0.9]);
    let mut rows = Rows::new();
    let mut row = |name, digest| rows.push((name, digest));
    row("frame_sum", over_lengths(|x, _, d| d.push(frame_sum(x))));
    row("frame_mean", over_lengths(|x, _, d| d.push(frame_mean(x))));
    row(
        "frame_exact_sum",
        over_lengths(|x, _, d| d.push(frame_exact_sum(x))),
    );
    row(
        "frame_exact_mean",
        over_lengths(|x, _, d| d.push(frame_exact_mean(x))),
    );
    row(
        "frame_centroid",
        over_frames(|a, _, w, d| d.extend(&frame_centroid(a, w))),
    );
    row(
        "frame_exact_centroid",
        over_frames(|a, _, w, d| d.extend(&frame_exact_centroid(a, w))),
    );
    row(
        "frame_covariance",
        over_frames(|a, b, w, d| d.extend(frame_covariance(a, b, w).as_flattened())),
    );
    row(
        "frame_centered_covariance",
        over_frames(|a, b, w, d| {
            d.extend(frame_centered_covariance(a, b, w, ca, cb).as_flattened());
        }),
    );
    row(
        "frame_exact_covariance",
        over_frames(|a, b, w, d| d.extend(frame_exact_covariance(a, b, w).as_flattened())),
    );
    row(
        "frame_kinetic",
        over_frames(|a, _, w, d| {
            let masses: Vec<f64> = w.iter().map(|w| w.abs()).collect();
            d.extend(&[frame_kinetic(&masses, a), frame_kinetic(w, a)]);
        }),
    );
    row(
        "frame_exact_kinetic",
        over_frames(|a, _, w, d| d.push(frame_exact_kinetic(w, a))),
    );
    row(
        "frame_rmsd",
        over_frames(|a, b, _, d| {
            d.push(frame_rmsd(a, b));
            // The squares of these leave the range of binary64.
            let far =
                |r: &Points| -> Vec<[f64; 3]> { r.iter().map(|r| r.map(|x| x * 1e200)).collect() };
            d.push(frame_rmsd(&far(a), &far(b)));
        }),
    );
    row(
        "frame_exact_sqdist",
        over_frames(|a, b, _, d| d.push(frame_exact_sqdist(a, b))),
    );
    row(
        "frame_kabsch_rotation",
        over_frames(|a, b, w, d| {
            let fit = frame_kabsch_rotation(&frame_covariance(a, b, w));
            d.extend(fit.rotation.as_flattened());
            d.push(fit.lambda);
        }),
    );
    row(
        "frame_singular_values",
        over_frames(|a, b, w, d| d.extend(&frame_singular_values(&frame_covariance(a, b, w)))),
    );
    let rotation = [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]];
    row(
        "frame_rotate",
        over_frames(|a, _, _, d| {
            let mut out = vec![[0.0; 3]; a.len()];
            frame_rotate(a, &rotation, ca, cb, &mut out);
            d.extend(out.as_flattened());
        }),
    );

    const BITS: &[(&str, u64)] = &[
        ("frame_sum", 0x3b0f_924f_a1c8_7024),
        ("frame_mean", 0xd79e_af1b_67d9_4308),
        ("frame_exact_sum", 0x8681_fefa_67e8_45c6),
        ("frame_exact_mean", 0x7b98_3443_fd3d_0e87),
        ("frame_centroid", 0x196e_62f6_23c4_48b7),
        ("frame_exact_centroid", 0xe52a_5938_e91e_ef19),
        ("frame_covariance", 0x4c77_f9f1_6786_50b6),
        ("frame_centered_covariance", 0xcff4_9514_b0b2_bf23),
        ("frame_exact_covariance", 0xebd5_282d_6bae_80c8),
        ("frame_kinetic", 0xc578_eebc_f91e_6d94),
        ("frame_exact_kinetic", 0xd008_171a_0896_539e),
        ("frame_rmsd", 0x5ca4_f8db_4f9b_f4e2),
        ("frame_exact_sqdist", 0x6f11_14d9_3a66_5b29),
        ("frame_kabsch_rotation", 0x5b86_cb15_4792_b581),
        ("frame_singular_values", 0x4b99_f7e3_da46_4833),
        ("frame_rotate", 0xb3d1_1ce1_67da_b43e),
    ];
    assert_table(BITS, &rows);
}

/// Digest of `f` over batches of points up to a few boxes apart, up to thousands of boxes
/// apart, and at `k + 1/2` boxes, where two images are equally far.
fn over_batches(lengths: [f64; 3], f: impl Fn(&Points, &Points, &mut Digest)) -> u64 {
    let mut digest = Digest::new();
    for n in (1..=35).chain([64, 257]) {
        let s = 16 * n as u64;
        let rows = |seed, spread| -> Vec<[f64; 3]> {
            let flat = spread_vector(seed, 3 * n, spread);
            flat.as_chunks().0.to_vec()
        };
        let origin = vec![[0.0; 3]; n];
        f(&rows(s, 1), &rows(s + 1, 3), &mut digest);
        f(&origin, &rows(s + 2, 5), &mut digest);
        f(&origin, &rows(s + 3, 14), &mut digest);
        let mut rng = SplitMix64(s + 4);
        let mut ties = rows(s + 5, 5);
        for k in 0..3 * n {
            if k % 4 != 0 {
                let boxes = (rng.next() % 40) as f64 - 19.5;
                ties.as_flattened_mut()[k] = boxes * lengths[k % 3];
            }
        }
        f(&origin, &ties, &mut digest);
    }
    digest.0
}

#[test]
fn batch_geometry_returns_the_recorded_bits() {
    use rg::batchgeom::*;
    let l = [8.0, 7.3, 11.1];
    let h = [[8.0, 0.4, 0.1], [0.2, 7.0, 0.3], [0.1, 0.2, 9.0]];
    let hinv = [
        [0.125_16, -0.007_1, -0.001_1],
        [-0.003_5, 0.143_3, -0.004_7],
        [-0.001_3, -0.003_1, 0.111_2],
    ];
    let mut rows = Rows::new();
    let mut row = |name, digest| rows.push((name, digest));
    let distances = |f: &dyn Fn(&Points, &Points, &mut [f64])| {
        over_batches(l, |ps, qs, d| {
            let mut out = vec![0.0; ps.len()];
            f(ps, qs, &mut out);
            d.extend(&out);
        })
    };
    let wraps = |f: &dyn Fn(&Points, &mut Points)| {
        over_batches(l, |_, qs, d| {
            let mut out = vec![[0.0; 3]; qs.len()];
            f(qs, &mut out);
            d.extend(out.as_flattened());
        })
    };
    row(
        "open_dist2_many",
        distances(&|ps, qs, out| open_dist2_many(ps[0], qs, out)),
    );
    row(
        "dist2_ortho_many",
        distances(&|ps, qs, out| dist2_ortho_many(l, ps[0], qs, out)),
    );
    row(
        "dist2_ortho_pairs",
        distances(&|ps, qs, out| dist2_ortho_pairs(l, ps, qs, out)),
    );
    row(
        "dist2_wrap_many",
        distances(&|ps, qs, out| dist2_wrap_many(&h, &hinv, ps[0], qs, out)),
    );
    row(
        "dist2_wrap_pairs",
        distances(&|ps, qs, out| dist2_wrap_pairs(&h, &hinv, ps, qs, out)),
    );
    row(
        "wrap_ortho_many",
        wraps(&|qs, out| wrap_ortho_many(l, qs, out)),
    );
    row("wrap_many", wraps(&|qs, out| wrap_many(&h, &hinv, qs, out)));
    let matrix = |f: fn(&Points, &mut [f64])| {
        over_batches(l, |_, qs, d| {
            let mut out = vec![0.0; qs.len() * qs.len()];
            f(qs, &mut out);
            d.extend(&out);
        })
    };
    row("open_pair_distances", matrix(open_pair_distances));
    row(
        "short_open_pair_distances",
        matrix(short_open_pair_distances),
    );

    const BITS: &[(&str, u64)] = &[
        ("open_dist2_many", 0xa75d_7c96_6763_ff9a),
        ("dist2_ortho_many", 0x8b11_981a_8ca3_2cc4),
        ("dist2_ortho_pairs", 0xaebd_d950_bfa1_92a3),
        ("dist2_wrap_many", 0x48f0_4646_28e4_6784),
        ("dist2_wrap_pairs", 0xe867_df76_1c83_bf5a),
        ("wrap_ortho_many", 0xe6cd_af1e_41dd_8c6a),
        ("wrap_many", 0x58c3_1d74_3bb1_a0cb),
        ("open_pair_distances", 0xf133_f8ac_d36b_6c0e),
        ("short_open_pair_distances", 0xf133_f8ac_d36b_6c0e),
    ];
    assert_table(BITS, &rows);
}

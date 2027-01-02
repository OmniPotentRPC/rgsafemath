// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Elementary kernels and cancellation-free probability complements
//! (`no_std`, no `libm` dependency).
//!
//! Certified kernels evaluate a double-double value and round it once. Each step is an
//! IEEE-754 operation with one defined result, so the output bits do not depend on
//! the architecture, nor on whether an FMA runs in hardware.
//!
//! - [`ln_certified`], [`ln_certified_slice`], [`ln_reduced`] and [`ln1p_certified`]:
//!   a 128-entry table reduces the argument exactly to `|r| <= 2^-7`, followed by a
//!   short series (Tang 1990, <https://doi.org/10.1145/98267.98294>).
//!   The slice runs that reduction on each lane.
//!   [`ln_fast`] repeats the reduction and stops the series after the eighth power.
//!   It is not the default. It stays within 1 ULP of [`ln_certified`].
//! - [`log2_certified`] and [`log10_certified`]: the logarithm of the significand from the
//!   same table times `1 / ln(b)` in double-double, and the exponent added to it. Neither
//!   rounds before the last step, so every power of the base has its exact logarithm
//! - [`exp_certified`]: 32-entry `2^(j/32)` table (Tang 1989,
//!   <https://doi.org/10.1145/63522.214389>), a degree-7 polynomial with
//!   refinement near rounding midpoints and single rounding on the subnormal grid
//! - [`expm1_certified`]: the same table with a degree-7 polynomial
//! - [`atan_certified`]: 33-entry `atan(i/32)` table and a degree-9 polynomial
//! - [`half_minus_atan_over_pi`]: the Cauchy upper tail `0.5 - atan(t)/pi`, which loses
//!   13 or more digits when it is formed by subtraction at large `t`
//! - [`one_minus_sum`]: `1 - sum(p)` on the compensated [`Sum2`] accumulator
//!
//! The error quoted with each kernel is the largest one found by the random searches of
//! `scripts/certify/sweep_hard_cases.c`, re-evaluated against 256-bit values. It is a
//! measurement, not a proved bound. All of them stay below [`ELEM_CERTIFIED_MAX_ULP`].

use crate::accurate;
use crate::eft::{Sum2, fma_dispatch, fma_f64, two_prod_fma};
use crate::lanes::{
    Kernel, Kernel2, Lanes, Table32, Table128, TableLanes, fast_two_sum, map_slice,
    map_slice_inplace, map_slice_parallel, map_slice_switch, map_slice2, map_switch_parallel,
    sign_not, sign_or, two_sum,
};
use crate::wide_sum::exact_sum_of;

#[inline(always)]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub(crate) fn copysign_f64(mag: f64, sign: f64) -> f64 {
    f64::from_bits(
        (mag.to_bits() & 0x7fff_ffff_ffff_ffff) | (sign.to_bits() & 0x8000_0000_0000_0000),
    )
}

// Adding this bias places the units bit of the argument at the last bit of the sum.
const ROUND_SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52

/// IEEE-754 round-to-nearest-even for `|z| < 2^51` without `std`.
#[inline(always)]
pub(crate) fn round_to_i64(z: f64) -> i64 {
    ((z + ROUND_SHIFT) - ROUND_SHIFT) as i64
}

/// Exact binary64 power of two `2^m` for `-1022 <= m <= 1023`.
#[inline(always)]
pub(crate) fn pow2_normal(m: i32) -> f64 {
    f64::from_bits(((m + 1023) as u64) << 52)
}

/// Set the quiet-NaN bit (`1 << 51`) without raising floating-point exceptions.
#[inline(always)]
pub(crate) fn quiet_nan(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | (1u64 << 51))
}

/// Scale positive `(hi + lo)` (with `|hi| >= |lo|`) by `2^m` with single
/// rounding across both normal and subnormal ranges.
///
/// Eliminates double rounding in the subnormal band (`eff_m <= -1023`):
/// - `shift == 1` (`eff_m == -1023`): exact bit-0 tie-breaking using `e`.
/// - `shift >= 2` (`eff_m <= -1024`): Boldo--Melquiond round-to-odd at 53 bits.
#[inline]
pub(crate) fn scale_pow2_exact_or_ro(hi: f64, lo: f64, m: i32) -> f64 {
    let (mut s, e) = fast_two_sum(hi, lo);
    let mut u = s.to_bits();
    let biased = ((u >> 52) & 0x7ff) as i32;
    let eff_m = (biased - 1023) + m;

    if eff_m >= -1022 {
        if (-1022..=1023).contains(&m) {
            return s * pow2_normal(m);
        }
        let half = m / 2;
        return (s * pow2_normal(half)) * pow2_normal(m - half);
    }

    let shift = -1022 - eff_m;
    if shift == 1 {
        if (u & 1) != 0 {
            if e > 0.0 || (e == 0.0 && (u & 2) != 0) {
                u += 1;
            } else {
                u -= 1;
            }
            s = f64::from_bits(u);
        }
    } else if shift <= 54 {
        if e != 0.0 && (u & 1) == 0 {
            if e > 0.0 {
                u += 1;
            } else {
                u -= 1;
            }
            s = f64::from_bits(u);
        }
    } else {
        return 0.0;
    }

    if m >= -1022 {
        s * pow2_normal(m)
    } else if m >= -1074 {
        s * f64::from_bits(1u64 << (m + 1074))
    } else {
        let pre = pow2_normal(m + 1074);
        (s * pre) * f64::from_bits(1)
    }
}

/// `ln(2)` high binary64 part (`f64::consts::LN_2`).
pub const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
/// `ln(2)` low correction (`ln(2) - LN2_HI` to ~106 bits).
pub const LN2_LO: f64 = f64::from_bits(0x3c7a_bc9e_3b39_803f);

const _: () = assert!(core::f64::consts::LN_2.to_bits() == LN2_HI.to_bits());

// ============================================================================
// Table-driven double-double logarithm, after Tang (1990, doi:10.1145/98267.98294)
// ============================================================================

/// `ln(2)` on a multiple of `2^-42`, so that `k * LN2_42_HI + L_hi` is exact for
/// every binary64 exponent `k` and every `L_hi` of [`LN_TABLE`].
pub(crate) const LN2_42_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
/// `ln(2) - LN2_42_HI`.
pub(crate) const LN2_42_LO: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);
/// `log10(2)` on a multiple of `2^-42`, so that `k * LOG10_2_42_HI` is exact for every
/// binary64 exponent `k`.
pub(crate) const LOG10_2_42_HI: f64 = f64::from_bits(0x3fd3_4413_509f_8000);
/// `log10(2) - LOG10_2_42_HI`.
pub(crate) const LOG10_2_42_LO: f64 = f64::from_bits(0xbd38_0433_b83b_532a);
/// `1 / ln(2)` to ~106 bits.
pub(crate) const INV_LN2_HI: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
pub(crate) const INV_LN2_LO: f64 = f64::from_bits(0x3c77_77d0_ffda_0d24);
/// `1 / ln(10)` to ~106 bits.
pub(crate) const INV_LN10_HI: f64 = f64::from_bits(0x3fdb_cb7b_1526_e50e);
pub(crate) const INV_LN10_LO: f64 = f64::from_bits(0x3c69_5355_baaa_fad3);

/// `(inv, L_hi, L_lo)` for the 128 intervals of `[0.6875, 1.375)`: 80 of width
/// `2^-8` below 1 and 48 of width `2^-7` above.
///
/// `inv` is the reciprocal of the interval midpoint on 7 or 8 fractional bits, so
/// `z * inv - 1` is exact and at most `2^-7` in magnitude. `L_hi + L_lo` is
/// `-ln(inv)`, with `L_hi` on a multiple of `2^-42`.
///
/// Written by `scripts/certify/kernel_tables_derive.py --write`.
pub(crate) static LN_TABLE: [(f64, u64, u64); 128] = [
    (1.453125, 0xbfd7_eaf8_3b82_b000, 0x3cee_4da6_2d0c_25ad),
    (1.4453125, 0xbfd7_92a5_5fdd_4000, 0xbd3e_89f0_5769_1fea),
    (1.4375, 0xbfd7_39d7_f6bb_d000, 0xbcba_7389_314f_eb50),
    (1.4296875, 0xbfd6_e08e_aa2b_a000, 0xbd1e_38c1_3931_8d71),
    (1.421875, 0xbfd6_86c8_1e9b_1000, 0xbd32_bb11_0af8_4054),
    (1.4140625, 0xbfd6_2c82_f2b9_c000, 0xbd3e_54bd_bd7c_8a98),
    (1.40625, 0xbfd5_d1bd_bf58_1000, 0x3d38_d6bd_c9c7_c238),
    (1.3984375, 0xbfd5_7677_1745_6000, 0x3d36_4ead_9524_d7ca),
    (1.390625, 0xbfd5_1aad_872e_0000, 0x3d3f_4bd8_db0a_7cc1),
    (1.3828125, 0xbfd4_be5f_9577_8000, 0x3d3d_7c92_cd9a_d824),
    (1.375, 0xbfd4_618b_c21c_6000, 0x3d13_d82f_484c_84cc),
    (1.3671875, 0xbfd4_0430_8686_a000, 0xbd3f_8ef4_3049_f7d3),
    (1.359375, 0xbfd3_a64c_5569_4000, 0xbd37_a71c_bcd7_35d0),
    (1.3515625, 0xbfd3_47dd_9a98_8000, 0x3d25_594d_d4c5_8092),
    (1.34375, 0xbfd2_e8e2_bae1_2000, 0x3d26_7b1e_99b7_2bd8),
    (1.3359375, 0xbfd2_895a_13de_8000, 0xbd3a_8d7a_d24c_13f0),
    (1.328125, 0xbfd2_2941_fbcf_8000, 0x3d3a_6976_f5eb_0963),
    (1.3203125, 0xbfd1_c898_c169_a000, 0x3d38_1410_e5c6_2aff),
    (1.3125, 0xbfd1_675c_abab_a000, 0xbd38_380e_731f_55c4),
    (1.3125, 0xbfd1_675c_abab_a000, 0xbd38_380e_731f_55c4),
    (1.3046875, 0xbfd1_058b_f9ae_5000, 0x3d34_ab9d_817d_52cd),
    (1.296875, 0xbfd0_a324_e273_9000, 0xbd0c_6bee_7ef4_030e),
    (1.2890625, 0xbfd0_4025_94b4_d000, 0xbcf0_36b8_9ef4_2d7f),
    (1.28125, 0xbfcf_b918_6d5e_4000, 0x3d0d_572a_ab99_3c87),
    (1.2734375, 0xbfce_f0ad_cbdc_6000, 0x3d2b_26b7_9c86_af24),
    (1.2734375, 0xbfce_f0ad_cbdc_6000, 0x3d2b_26b7_9c86_af24),
    (1.265625, 0xbfce_2707_6e2b_0000, 0x3d3a_342c_2af0_003c),
    (1.2578125, 0xbfcd_5c21_6b4f_c000, 0x3d21_ba91_bbca_681b),
    (1.25, 0xbfcc_8ff7_c79a_a000, 0x3d27_794f_689f_8434),
    (1.2421875, 0xbfcb_c286_742d_8000, 0xbd39_ac53_f39d_121c),
    (1.2421875, 0xbfcb_c286_742d_8000, 0xbd39_ac53_f39d_121c),
    (1.234375, 0xbfca_f3c9_4e80_c000, 0x3cba_4e63_3fcd_9066),
    (1.2265625, 0xbfca_23bc_1fe2_c000, 0x3d35_39cd_91dc_9f0b),
    (1.21875, 0xbfc9_525a_9cf4_6000, 0x3d32_9713_7d9f_158f),
    (1.21875, 0xbfc9_525a_9cf4_6000, 0x3d32_9713_7d9f_158f),
    (1.2109375, 0xbfc8_7fa0_6520_c000, 0xbd32_2120_4012_02fc),
    (1.203125, 0xbfc7_ab89_0210_e000, 0x3d2b_db90_7253_4a58),
    (1.1953125, 0xbfc6_d60f_e719_e000, 0x3d3b_c6e5_5713_4767),
    (1.1953125, 0xbfc6_d60f_e719_e000, 0x3d3b_c6e5_5713_4767),
    (1.1875, 0xbfc5_ff30_70a7_a000, 0x3d38_586f_183b_ebf2),
    (1.1796875, 0xbfc5_26e5_e3a1_c000, 0x3d37_90ba_37fc_5238),
    (1.1796875, 0xbfc5_26e5_e3a1_c000, 0x3d37_90ba_37fc_5238),
    (1.171875, 0xbfc4_4d2b_6ccb_8000, 0x3d17_0cc1_6135_783c),
    (1.1640625, 0xbfc3_71fc_201e_8000, 0xbd3e_e877_9b2d_8abc),
    (1.1640625, 0xbfc3_71fc_201e_8000, 0xbd3e_e877_9b2d_8abc),
    (1.15625, 0xbfc2_9552_f820_0000, 0x3d35_b967_f447_1dfc),
    (1.1484375, 0xbfc1_b72a_d52f_6000, 0xbd2e_80a4_1811_a396),
    (1.1484375, 0xbfc1_b72a_d52f_6000, 0xbd2e_80a4_1811_a396),
    (1.140625, 0xbfc0_d77e_7cd0_8000, 0xbd3c_b2cd_2ee2_f482),
    (1.1328125, 0xbfbf_ec91_31dc_0000, 0x3d35_4555_d1ae_6607),
    (1.1328125, 0xbfbf_ec91_31dc_0000, 0x3d35_4555_d1ae_6607),
    (1.125, 0xbfbe_2707_6e2b_0000, 0x3d2a_342c_2af0_003c),
    (1.1171875, 0xbfbc_5e54_8f5b_c000, 0xbd1d_0c57_585f_be06),
    (1.1171875, 0xbfbc_5e54_8f5b_c000, 0xbd1d_0c57_585f_be06),
    (1.109375, 0xbfba_926d_3a4a_c000, 0xbd35_6365_0bd2_2a9c),
    (1.109375, 0xbfba_926d_3a4a_c000, 0xbd35_6365_0bd2_2a9c),
    (1.1015625, 0xbfb8_c345_d631_8000, 0xbd3b_20f5_acb4_2a66),
    (1.09375, 0xbfb6_f0d2_8ae5_8000, 0x3d34_b464_1b66_4613),
    (1.09375, 0xbfb6_f0d2_8ae5_8000, 0x3d34_b464_1b66_4613),
    (1.0859375, 0xbfb5_1b07_3f06_0000, 0xbd38_3f69_278e_686a),
    (1.0859375, 0xbfb5_1b07_3f06_0000, 0xbd38_3f69_278e_686a),
    (1.078125, 0xbfb3_41d7_961b_c000, 0xbd31_d092_9983_7610),
    (1.0703125, 0xbfb1_6536_eea3_8000, 0x3d14_7c5e_768f_a309),
    (1.0703125, 0xbfb1_6536_eea3_8000, 0x3d14_7c5e_768f_a309),
    (1.0625, 0xbfaf_0a30_c011_8000, 0x3d2d_599e_8336_8e91),
    (1.0625, 0xbfaf_0a30_c011_8000, 0x3d2d_599e_8336_8e91),
    (1.0546875, 0xbfab_42dd_7119_8000, 0x3d1c_827a_e5d6_704c),
    (1.0546875, 0xbfab_42dd_7119_8000, 0x3d1c_827a_e5d6_704c),
    (1.046875, 0xbfa7_7458_f633_0000, 0x3d31_81dc_e586_af09),
    (1.0390625, 0xbfa3_9e87_b9fe_8000, 0xbd3e_afd4_80ad_9015),
    (1.0390625, 0xbfa3_9e87_b9fe_8000, 0xbd3e_afd4_80ad_9015),
    (1.03125, 0xbf9f_829b_0e78_0000, 0xbd29_8026_7c7e_09e4),
    (1.03125, 0xbf9f_829b_0e78_0000, 0xbd29_8026_7c7e_09e4),
    (1.0234375, 0xbf97_b91b_07d6_0000, 0x3d33_b955_b602_ace4),
    (1.0234375, 0xbf97_b91b_07d6_0000, 0x3d33_b955_b602_ace4),
    (1.015625, 0xbf8f_c0a8_b0fc_0000, 0xbcdf_1e7c_f6d3_a69c),
    (1.015625, 0xbf8f_c0a8_b0fc_0000, 0xbcdf_1e7c_f6d3_a69c),
    (1.0078125, 0xbf7f_e02a_6b10_0000, 0xbd19_e23f_0dda_40e4),
    (1.0, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (1.0, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (1.0, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0.98828125, 0x3f88_2448_a388_0000, 0x3d34_5544_12c5_84e0),
    (0.98046875, 0x3f94_32a9_2598_0000, 0x3d09_8139_9286_37fe),
    (0.97265625, 0x3f9c_63d2_ec15_0000, 0xbd35_439c_e030_a687),
    (0.96484375, 0x3fa2_52f3_2f8d_0000, 0x3d28_3e9a_e021_b67b),
    (0.95703125, 0x3fa6_7c94_f2d4_8000, 0x3d3d_ac20_827c_ca0c),
    (0.953125, 0x3fa8_94aa_149f_8000, 0x3d39_a19a_8be9_7661),
    (0.9453125, 0x3fac_cb73_cddd_8000, 0x3d39_65c3_6e09_f5fe),
    (0.9375, 0x3fb0_8598_b59e_4000, 0xbd17_e5dd_7009_902c),
    (0.9296875, 0x3fb2_aa04_a447_0000, 0x3d37_a48b_a8b1_cb41),
    (0.92578125, 0x3fb3_bdf5_a7d2_0000, 0xbd31_9bd0_ad12_5895),
    (0.91796875, 0x3fb5_e95a_4d97_8000, 0x3d31_cb7c_e1d1_7171),
    (0.91015625, 0x3fb8_197e_2f41_0000, 0xbd3c_0fe4_60d2_0041),
    (0.90625, 0x3fb9_335e_5d59_4000, 0x3d23_115c_3abd_47da),
    (0.8984375, 0x3fbb_6ac8_8dad_4000, 0x3d3b_1bdf_f502_25c7),
    (0.890625, 0x3fbd_a727_6384_4000, 0x3d1a_8940_1fa7_1733),
    (0.88671875, 0x3fbe_c739_830a_0000, 0x3d31_1fcb_a80c_dd10),
    (0.87890625, 0x3fc0_8598_b59e_4000, 0xbd27_e5dd_7009_902c),
    (0.875, 0x3fc1_178e_8227_e000, 0x3d21_ef78_ce2d_07f2),
    (0.8671875, 0x3fc2_3d71_2a49_c000, 0x3d10_0d23_8fd3_df5c),
    (0.86328125, 0x3fc2_d161_0c86_8000, 0x3d03_9d6c_cb81_b4a1),
    (0.85546875, 0x3fc3_fb45_a599_2000, 0x3d31_9713_c0ca_e559),
    (0.8515625, 0x3fc4_913d_8333_c000, 0xbd35_3e43_5581_24c4),
    (0.84375, 0x3fc5_bf40_6b54_4000, 0xbd12_7023_eb68_981c),
    (0.83984375, 0x3fc6_574e_be8c_2000, 0xbd39_8c1d_34f0_f462),
    (0.83203125, 0x3fc7_898d_8544_4000, 0x3d38_e67b_e3db_af3f),
    (0.828125, 0x3fc8_23c1_6551_a000, 0x3d1e_0ddb_9a63_1e83),
    (0.82421875, 0x3fc8_beaf_eb39_0000, 0xbd07_3d54_aae9_2cd1),
    (0.81640625, 0x3fc9_f6c4_0708_a000, 0xbd33_37d9_4bcd_3f43),
    (0.8125, 0x3fca_93ed_3c8a_e000, 0xbd28_7243_5056_2169),
    (0.80859375, 0x3fcb_31d8_575b_c000, 0x3d3c_794e_562a_63cb),
    (0.80078125, 0x3fcc_6ffb_c6f0_0000, 0x3d3e_e138_d3a6_9d43),
    (0.796875, 0x3fcd_1037_f265_6000, 0xbd08_4a7e_75b6_f6e4),
    (0.79296875, 0x3fcd_b13d_b0d4_8000, 0x3d32_806a_8475_27e6),
    (0.7890625, 0x3fce_530e_ffe7_2000, 0xbd3f_dbdb_b13f_7c18),
    (0.78125, 0x3fcf_991c_6cb3_c000, 0xbd39_0d04_cd7c_c834),
    (0.77734375, 0x3fd0_1eae_5626_c000, 0x3d3a_43dc_fade_85ae),
    (0.7734375, 0x3fd0_7138_604d_6000, 0xbd3e_7632_4e91_2b17),
    (0.76953125, 0x3fd0_c42d_6761_6000, 0x3d27_188b_163c_eae9),
    (0.765625, 0x3fd1_178e_8227_e000, 0x3d31_ef78_ce2d_07f2),
    (0.7578125, 0x3fd1_bf99_635a_7000, 0xbd31_ac89_575c_2125),
    (0.75390625, 0x3fd2_1445_6d0e_c000, 0xbd3c_af04_28b7_28a3),
    (0.75, 0x3fd2_6962_1134_e000, 0xbd31_b61f_1052_2625),
    (0.74609375, 0x3fd2_bef0_7cdc_9000, 0x3d2a_9cfa_4a50_04f4),
    (0.7421875, 0x3fd3_14f1_e1d3_6000, 0xbd28_e27a_d321_3cb8),
    (0.73828125, 0x3fd3_6b67_76be_1000, 0x3d11_6ecd_b0f1_77c8),
    (0.734375, 0x3fd3_c252_7733_3000, 0x3d18_3b54_b606_bd5c),
    (0.73046875, 0x3fd4_19b4_23d5_f000, 0xbd3c_e379_226d_e3ec),
];

/// [`LN_TABLE`] in the three rows that [`Lanes::lookup128`] gathers.
static LN_LANES: Table128 = ln_lanes();

const fn ln_lanes() -> Table128 {
    let (mut inv, mut hi, mut lo) = ([0.0; 128], [0.0; 128], [0.0; 128]);
    let mut i = 0;
    while i < 128 {
        inv[i] = LN_TABLE[i].0;
        hi[i] = f64::from_bits(LN_TABLE[i].1);
        lo[i] = f64::from_bits(LN_TABLE[i].2);
        i += 1;
    }
    Table128 { inv, hi, lo }
}

/// `t + ln(1 + r)` as an unevaluated sum, for `|r| <= 2^-7` and either
/// `|t_hi| > |r|` or `t_hi == 0`.
#[inline(always)]
fn ln_tail<L: Lanes>(t_hi: L, t_lo: L, r: L) -> (L, L) {
    const TWO27: f64 = 134_217_728.0;
    let (s, s_lo) = fast_two_sum(t_hi, r);
    // r = rh + rl with rh on 26 bits, so h = rh^2 / 2 is exact without an FMA.
    let w = r * L::splat(TWO27);
    let rh = (r + w) - w;
    let rl = r - rh;
    let half = L::splat(0.5);
    let h = half * rh * rh;
    let h_lo = half * rl * (rh + r);
    let hi = s - h;
    let e = (s - hi) - h;
    // r^3 (1/3 - r/4 + r^2/5 - ... - r^7/10)
    let r2 = r * r;
    let p = ((L::splat(1.0 / 3.0) - r * L::splat(0.25))
        + r2 * (L::splat(0.2) - r * L::splat(1.0 / 6.0)))
        + (r2 * r2)
            * ((L::splat(1.0 / 7.0) - r * L::splat(0.125))
                + r2 * (L::splat(1.0 / 9.0) - r * L::splat(0.1)));
    (hi, ((s_lo + e) - h_lo) + (t_lo + (r * r2) * p))
}

/// `z * inv - 1` without rounding, for a `z` in the interval of the [`LN_TABLE`] entry
/// `inv`.
///
/// `zh` has 26 bits, `z - zh` has 27 and `inv` at most 9, so both products are exact.
#[inline(always)]
fn ln_argument<L: Lanes>(z: L, inv: L) -> L {
    let zh = z.and_mask(0xffff_ffff_f800_0000);
    (zh * inv - L::splat(1.0)) + (z - zh) * inv
}

/// `(t, t_lo, r, q)` with `ln(2^k x) = t + t_lo + ln(1 + r)` and `1 + r = q x`, for a normal
/// `x > 0` and `k` as an integer in the bits of the lanes. The operations are those of
/// [`ln_reduce`].
#[inline(always)]
fn ln_reduce_lanes<L: Lanes + TableLanes>(x: L, k: L) -> (L, L, L, L) {
    let tmp = x.sub_bits(0x3fe6_0000_0000_0000);
    let k = k.add_bits(tmp.sar_bits::<52>());
    let exponent = tmp.and_mask(0xfff0_0000_0000_0000);
    let z = x.sub_bits_lanes(exponent);
    let (inv, l_hi, l_lo) = TableLanes::lookup128(tmp.shr_bits::<45>(), &LN_LANES);
    let kf = k.i64_bits_to_f64();
    let t_hi = kf * L::splat(LN2_42_HI) + l_hi;
    let t_lo = kf * L::splat(LN2_42_LO) + l_lo;
    let scale = L::splat(1.0).sub_bits_lanes(exponent);
    (t_hi, t_lo, ln_argument(z, inv), inv * scale)
}

/// `ln(x)` for finite `x > 0`, as the unevaluated sum from [`ln_dd`]. The operations are the
/// same, one lane at a time.
#[inline(always)]
fn ln_dd_lanes<L: Lanes + TableLanes>(x: L) -> (L, L) {
    const TWO54: f64 = 18_014_398_509_481_984.0;
    const SUB_BIAS: u64 = (-54i64) as u64;
    let sub = x.ult_bit(0x0010_0000_0000_0000);
    let ix = L::blend(sub, x, x * L::splat(TWO54));
    let k0 = L::blend(sub, L::splat_bits(0), L::splat_bits(SUB_BIAS));
    let (t_hi, t_lo, r, _) = ln_reduce_lanes(ix, k0);
    ln_tail(t_hi, t_lo, r)
}

/// `ln(1 + t + t_lo)` as an unevaluated sum, for `t > -1 + 2^-40` and `|t_lo| <= 2^-44 |t|`. The
/// absolute error is about `2^-75`, and next to 0 the relative error is as small.
#[inline(always)]
pub(crate) fn ln1p_dd_lanes<L: Lanes>(t: L, t_lo: L) -> (L, L) {
    const TWO_M8: f64 = 1.0 / 256.0;
    let (x, x_err) = two_sum(L::splat(1.0), t);
    let (l, l_lo, r, q) = ln_reduce_lanes(x, L::splat_bits(0));
    // The table has ln(1) = 0 next to 1, where `t` itself keeps the digits that `x` loses.
    let near = t.abs_within(TWO_M8).shr_bits::<63>();
    let r = L::blend(near, r, t);
    let r_lo = L::blend(near, (x_err + t_lo) * q, t_lo);
    let (hi, lo) = ln_tail(l, l_lo, r);
    // r_lo / (1 + r)
    (hi, lo + (r_lo - r_lo * (r - r * r)))
}

/// [`ln1p_dd`] on every lane, with the same bits, for `-0.5 <= t <= 1`.
#[inline(always)]
pub(crate) fn ln1p_scalar_lanes<L: Lanes + TableLanes>(t: L, t_lo: L) -> (L, L) {
    let zero = L::splat(0.0);
    ln_or_ln1p_lanes(zero, (L::splat(-1.0), zero), (t, t_lo))
}

/// `ln(-(m + m_lo))` in the lanes with the sign bit of `mask` set, and [`ln1p_dd`] in the
/// others.
#[inline(always)]
fn ln_or_ln1p_lanes<L: Lanes + TableLanes>(
    mask: L,
    (m, m_lo): (L, L),
    (t, t_lo): (L, L),
) -> (L, L) {
    let zero = L::splat(0.0);
    let (s, s_lo) = two_sum(L::splat(1.0), t);
    // The cutoff of `ln1p_dd` is strict.
    let small = t
        .abs_within(f64::from_bits(LN1P_SMALL.to_bits() - 1))
        .and_not(mask);
    let (l, l_lo, r, _) = ln_reduce_lanes(L::select(mask, -m, s), L::splat_bits(0));
    let (hi, lo) = ln_tail(
        L::select(small, zero, l),
        L::select(small, zero, l_lo),
        L::select(small, t, r),
    );
    let quotient = L::select(mask, m_lo, s_lo + t_lo) / L::select(mask, m, s);
    (hi, lo + L::select(small, t_lo - t_lo * t, quotient))
}

/// `ln(1 - exp(-a))` as an unevaluated sum on every lane, for `a` in `[2^-1000, 45]`. The two
/// formulas of the scalar kernel share one exponential and one logarithm.
#[inline(always)]
pub(crate) fn log1mexp_dd_lanes<L: Lanes + TableLanes>(a: L) -> (L, L) {
    let (table, poly) = exp_split_lanes(-a);
    let (q, q_lo) = exp_product(table, poly);
    ln_or_ln1p_lanes(
        a.abs_within(LN2_HI),
        expm1_product(table, poly),
        (-q, -q_lo),
    )
}

/// `(k, l, l_lo, r)` with `x = 2^k z`, `ln(z) = l + l_lo + ln(1 + r)` and `|r| <= 2^-7`, for
/// finite `x > 0`. `k` and `r` have no rounding error.
#[inline(always)]
fn ln_split(x: f64) -> (f64, f64, f64, f64) {
    const TWO54: f64 = 18_014_398_509_481_984.0;
    let mut ix = x.to_bits();
    let mut k = 0i64;
    if ix < 0x0010_0000_0000_0000 {
        ix = (x * TWO54).to_bits();
        k = -54;
    }
    // x = 2^k z with z in [0.6875, 1.375), which keeps k = 0 on both sides of 1.
    let tmp = ix.wrapping_sub(0x3fe6_0000_0000_0000);
    k += (tmp as i64) >> 52;
    let z = f64::from_bits(ix.wrapping_sub(tmp & 0xfff0_0000_0000_0000));
    let (inv, l_hi, l_lo) = LN_TABLE[((tmp >> 45) & 127) as usize];
    (
        k as f64,
        f64::from_bits(l_hi),
        f64::from_bits(l_lo),
        ln_argument(z, inv),
    )
}

/// `(t, t_lo, r)` with `ln(x) = t + t_lo + ln(1 + r)` and `|r| <= 2^-7`, for finite
/// `x > 0`. `t` and `r` have no rounding error, and `t + t_lo` has one rounding.
#[inline(always)]
pub(crate) fn ln_reduce(x: f64) -> (f64, f64, f64) {
    let (k, l, l_lo, r) = ln_split(x);
    (k * LN2_42_HI + l, k * LN2_42_LO + l_lo, r)
}

/// `ln(x)` for finite `x > 0` as an unevaluated sum.
#[inline(always)]
pub(crate) fn ln_dd(x: f64) -> (f64, f64) {
    let (t_hi, t_lo, r) = ln_reduce(x);
    ln_tail(t_hi, t_lo, r)
}

/// `ln(1 + t + t_lo)` as an unevaluated sum, for finite `t + t_lo > -1` with
/// `|t_lo| <= 2^-44 |t|`.
#[inline(always)]
pub(crate) fn ln1p_dd(t: f64, t_lo: f64) -> (f64, f64) {
    if abs_f64(t) < 0.007_812_5 {
        let (hi, lo) = ln_tail(0.0, 0.0, t);
        return (hi, lo + (t_lo - t_lo * t));
    }
    let (s, s_lo) = two_sum(1.0, t);
    let (hi, lo) = ln_dd(s);
    (hi, lo + (s_lo + t_lo) / s)
}

/// The factor of [`round_checked`] for a relative distance.
pub(crate) const fn margin(distance: f64) -> f64 {
    // 2^54: covers the tighter lower half-ULP at powers of two (`2^-54 * |y|`).
    1.0 / (1.0 - 18_014_398_509_481_984.0 * distance)
}

/// `hi + lo` rounded, and the sign bit set in the lanes where every number within the relative
/// distance of `margin` around that sum rounds to the same binary64 value. Requires `|hi| >= |lo|`.
///
/// `rest` has no rounding error. If `margin * rest` does not reach past the midpoint between
/// `y` and its neighbour at distance `d`, then `rest` stays away from that midpoint by at
/// least `2^54 * distance * d`. Since `|y| <= 2^54 * d` even on the lower side of a power of
/// two, every value within `distance * |y|` of `hi + lo` rounds to `y`.
#[inline(always)]
fn round_checked<L: Lanes>(hi: L, lo: L, margin: f64) -> (L, L) {
    let y = hi + lo;
    let rest = lo - (y - hi);
    let moved = y + rest * L::splat(margin);
    (y, (moved - y).abs_within(0.0))
}

/// Strict bound on the relative error of [`ln_dd`].
///
/// The terms from `r^3` onward have at most ten rounding errors (`<= 5 * 2^-52 * r^2 / 3 <= 2.3e-20`)
/// and truncation `< 8e-23` at `|r| <= 2^-7`.
pub(crate) const LN_ERROR: f64 = 3.0e-20;

/// `ln(x)` for finite `x > 0`, rounded by [`round_checked`].
#[inline(always)]
fn ln_checked<L: Lanes>((hi, lo): (L, L)) -> (L, L) {
    round_checked(hi, lo, const { margin(LN_ERROR) })
}

/// Body of [`ln_certified`]: two-phase Ziv test with 128-bit integer fallback.
#[inline(always)]
pub(crate) fn ln_correct(x: f64) -> f64 {
    if !(x > 0.0 && x < f64::INFINITY) {
        return ln_inline(x);
    }
    let (y, right) = ln_checked(ln_dd(x));
    if right.all_negative() {
        y
    } else {
        accurate::ln(x)
    }
}

/// `ln(x)` with one rounding of [`ln_dd`], inlined into internal kernels.
#[inline(always)]
pub(crate) fn ln_inline(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let (hi, lo) = ln_dd(x);
    hi + lo
}

fma_dispatch! {
    /// Natural logarithm over the full binary64 domain, subnormal inputs included,
    /// correctly rounded (`<= 0.5 ULP` round-to-nearest-even).
    ///
    /// `x = 2^k z` with `z` in `[0.6875, 1.375)`. A 128-entry table reduces `z` exactly
    /// to `|r| <= 2^-7`, and the result is summed in double-double and checked against
    /// a sound Ziv rounding margin. The rare arguments near a rounding midpoint fall
    /// back to 128-bit integer arithmetic.
    pub fn ln_certified(x: f64) -> f64 => crate::quick::ln, else ln_correct;
}

pub(crate) struct Ln;

impl Kernel<1> for Ln {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.all_positive_finite()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        Self::eval_checked(x).0
    }
    #[inline(always)]
    fn eval_checked<L: Lanes + TableLanes>(x: L) -> ([L; 1], Option<L>) {
        let (y, right) = ln_checked(ln_dd_lanes(x));
        ([y], Some(right))
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [ln_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        x > 0.0 && x.is_finite()
    }
}

/// `out[i] = ln_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A lane that holds a
/// NaN, a zero, a negative, or an infinity uses `ln_certified`, and so does a lane
/// whose result is too close to a rounding midpoint. The other lanes stay on the
/// vector kernel.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn ln_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Ln, 1>(xs, [out]);
}

/// `ln(x)` for finite `x > 0`, with the reduction of [`ln_dd_lanes`] and a
/// shorter tail.
///
/// [`fast_two_sum`] keeps the cancellation between the table value and `r`.
/// The tail is an eighth-degree Horner form, and each product is an FMA.
#[inline(always)]
fn ln_fast_finite<L: Lanes + TableLanes>(x: L) -> L {
    const TWO54: f64 = 18_014_398_509_481_984.0;
    const SUB_BIAS: u64 = (-54i64) as u64;
    let sub = x.ult_bit(0x0010_0000_0000_0000);
    let ix = L::blend(sub, x, x * L::splat(TWO54));
    let k0 = L::blend(sub, L::splat_bits(0), L::splat_bits(SUB_BIAS));
    let tmp = ix.sub_bits(0x3fe6_0000_0000_0000);
    let k = k0.add_bits(tmp.sar_bits::<52>());
    let z = ix.sub_bits_lanes(tmp.and_mask(0xfff0_0000_0000_0000));
    let (inv, l_hi, l_lo) = L::lookup128(tmp.shr_bits::<45>(), &LN_LANES);
    let kf = k.i64_bits_to_f64();
    let t_hi = kf * L::splat(LN2_42_HI) + l_hi;
    let t_lo = kf * L::splat(LN2_42_LO) + l_lo;
    let r = ln_argument(z, inv);
    let (s, s_lo) = fast_two_sum(t_hi, r);
    let p = (-r).fma(
        (-r).fma(
            (-r).fma(
                (-r).fma(
                    (-r).fma(
                        (-r).fma(L::splat(0.125), L::splat(1.0 / 7.0)),
                        L::splat(1.0 / 6.0),
                    ),
                    L::splat(0.2),
                ),
                L::splat(0.25),
            ),
            L::splat(1.0 / 3.0),
        ),
        L::splat(0.5),
    );
    let h = (r * r) * p;
    (s - h) + (s_lo + t_lo)
}

/// Body of [`ln_fast`].
#[inline(always)]
fn ln_fast_inline(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    ln_fast_finite(x)
}

fma_dispatch! {
    /// Optional natural logarithm. Same special values as [`ln_certified`].
    ///
    /// The series stops after the eighth power of the reduced argument, and each
    /// product is an FMA. This is not the default. [`ln_fast`] stays within 1 ULP
    /// of [`ln_certified`].
    pub fn ln_fast(x: f64) -> f64 => ln_fast_inline;
}

pub(crate) struct LnFast;

impl Kernel<1> for LnFast {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        x.all_positive_finite()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [ln_fast_finite(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [ln_fast(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        x > 0.0 && x.is_finite()
    }
}

/// `out[i] = ln_fast(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A lane that holds a
/// NaN, a zero, a negative, or an infinity uses `ln_fast`. The other lanes stay
/// on the vector kernel. [`ln_certified_slice`] remains the default.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn ln_fast_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<LnFast, 1>(xs, [out]);
}

/// `ln(m)` for a mantissa `m` in `[1, 2)`. Same kernel and same bits as
/// [`ln_certified`].
#[inline]
#[must_use]
pub fn ln_reduced(m: f64) -> f64 {
    ln_certified(m)
}

/// Body of [`ln1p_certified`].
#[inline(always)]
pub(crate) fn ln1p_inline(t: f64) -> f64 {
    if t.is_nan() || t < -1.0 {
        return f64::NAN;
    }
    if t == -1.0 {
        return f64::NEG_INFINITY;
    }
    if t == 0.0 || t == f64::INFINITY {
        return t;
    }
    let (hi, lo) = ln1p_dd(t, 0.0);
    hi + lo
}

fma_dispatch! {
    /// `ln(1 + t)` for `t > -1` without cancellation near `t = 0`.
    ///
    /// `1 + t` is held as an exact two-term sum on the kernel of [`ln_certified`]. The
    /// largest error found is `0.501 ULP`.
    pub fn ln1p_certified(t: f64) -> f64 => crate::quick::ln1p, else ln1p_inline;
}

/// `|t| < 2^-7`, the cutoff in [`ln1p_dd`].
const LN1P_SMALL: f64 = 0.007_812_5;

#[inline(always)]
fn ln1p_fast<L: Lanes>(t: L) -> L {
    // Sign bit set for `-0.5 <= t <= 1e6`, excluding zero.
    let wide = t.abs().abs_within(1.0e6);
    let lo = t + L::splat(0.5);
    let zero = t.abs().sub_bits(1);
    wide.and_not(lo).and_not(zero)
}

/// [`ln1p_dd`] with a zero low part, on every lane, then one rounding.
#[inline(always)]
fn ln1p_lanes<L: Lanes + TableLanes>(t: L) -> L {
    let limit = f64::from_bits(LN1P_SMALL.to_bits() - 1);
    let small = t.abs().abs_within(limit).shr_bits::<63>();
    let (hi_s, lo_s) = ln_tail(L::splat(0.0), L::splat(0.0), t);
    let lo_s = lo_s + (L::splat(0.0) - L::splat(0.0) * t);
    let (s, s_lo) = two_sum(L::splat(1.0), t);
    let (hi_b, lo_b) = ln_dd_lanes(s);
    let lo_b = lo_b + s_lo / s;
    let hi = L::blend(small, hi_b, hi_s);
    let lo = L::blend(small, lo_b, lo_s);
    hi + lo
}

struct Ln1p;

impl Kernel<1> for Ln1p {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        ln1p_fast(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [ln1p_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [ln1p_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        Self::covers(x)
    }
}

/// `out[i] = ln1p_certified(xs[i])`, with the same bits.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn ln1p_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Ln1p, 1>(xs, [out]);
}

/// [`ln1p_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn ln1p_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_slice_parallel::<Ln1p>(xs, out);
}

/// The logarithm of finite `x > 0` to the base `b`, as an unevaluated sum, given
/// `1 / ln(b)` and `log_b(2)` as unevaluated sums. The high part of `log_b(2)` times
/// a binary64 exponent has to be exact.
///
/// The exponent does not pass through the natural logarithm. It dominates the result
/// outside `[0.6875, 1.375)`, where it is not 0.
#[inline(always)]
pub(crate) fn log_base_dd(x: f64, inv_ln_b: (f64, f64), log_b_2: (f64, f64)) -> (f64, f64) {
    let (k, l, l_lo, r) = ln_split(x);
    let (l, l_lo) = ln_tail(l, l_lo, r);
    let (p, p_lo) = mul_hi_lo(l, l_lo, inv_ln_b.0, inv_ln_b.1);
    let (s, s_lo) = two_sum(k * log_b_2.0, p);
    (s, s_lo + (p_lo + k * log_b_2.1))
}

/// Strict bound on the relative error of [`log_base_dd`]. The product with `1 / ln(b)` adds
/// three rounding errors and the omitted `l_lo * inv_ln_b.1` term to [`LN_ERROR`].
const LOG_BASE_ERROR: f64 = 4.5e-20;

/// [`log_base_dd`] rounded correctly (`<= 0.5 ULP`), with IEEE-754 special values.
#[inline(always)]
fn log_base(
    x: f64,
    inv_ln_b: (f64, f64),
    log_b_2: (f64, f64),
    accurate_fn: impl FnOnce(f64) -> f64,
) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let (hi, lo) = log_base_dd(x, inv_ln_b, log_b_2);
    let (y, right) = round_checked(hi, lo, const { margin(LOG_BASE_ERROR) });
    if right.all_negative() {
        y
    } else {
        accurate_fn(x)
    }
}

/// Body of [`log2_certified`].
#[inline(always)]
pub(crate) fn log2_inline(x: f64) -> f64 {
    log_base(x, (INV_LN2_HI, INV_LN2_LO), (1.0, 0.0), accurate::log2)
}

fma_dispatch! {
    /// Logarithm to the base 2 over the full binary64 domain, subnormal inputs included,
    /// correctly rounded (`<= 0.5 ULP`). The result for a power of two is its exact exponent.
    pub fn log2_certified(x: f64) -> f64 => crate::quick::log2, else log2_inline;
}

/// Body of [`log10_certified`].
#[inline(always)]
pub(crate) fn log10_inline(x: f64) -> f64 {
    log_base(
        x,
        (INV_LN10_HI, INV_LN10_LO),
        (LOG10_2_42_HI, LOG10_2_42_LO),
        accurate::log10,
    )
}

fma_dispatch! {
    /// Logarithm to the base 10 over the full binary64 domain, subnormal inputs included,
    /// correctly rounded (`<= 0.5 ULP`). The result for a power of ten that is a binary64
    /// number, `1` to `1e22`, is its exact exponent.
    pub fn log10_certified(x: f64) -> f64 => crate::quick::log10, else log10_inline;
}

// ============================================================================
// Sollya/Remez-certified exp, expm1, atan, and no_std half_minus_atan_over_pi
// ============================================================================

/// Strict upper bound on the relative polynomial approximation error of
/// [`exp_certified`] on `|r| <= ln(2)/64` (Sollya 8.0 supnorm: `1.3461e-19`).
pub const EXP_POLY_REL_BOUND: f64 = 1.35e-19;

/// Strict upper bound on the relative polynomial approximation error of
/// [`expm1_certified`] near `0` on `|r| <= ln(2)/64` (Sollya 8.0 supnorm: `1.1856e-20`).
pub const EXPM1_POLY_REL_BOUND: f64 = 1.2e-20;

/// Strict upper bound on the relative polynomial approximation error of
/// [`atan_certified`] on `|t| <= 1/64` (Sollya 8.0 supnorm: `1.9515e-22`).
pub const ATAN_POLY_REL_BOUND: f64 = 2.0e-22;

/// Upper limit, in ULP, that the certification scripts and tests enforce for the kernels
/// of this module and the special functions built on them. It is not a proved bound.
pub const ELEM_CERTIFIED_MAX_ULP: f64 = 0.52;

/// `32 / ln(2)` for the Cody--Waite range reduction `k = round(x * 32 / ln(2))`
/// (Cody and Waite, Software Manual for the Elementary Functions, Prentice-Hall 1980, with a
/// notice at <https://doi.org/10.1016/0096-0551(81)90076-x>).
pub(crate) const INV_LN2_32: f64 = f64::from_bits(0x4047_1547_652b_82fe);
/// High 33-bit part of `ln(2)/32` (bottom 20 mantissa bits zero -> `k * LN2_32_HI` is bit-exact).
pub(crate) const LN2_32_HI: f64 = f64::from_bits(0x3f96_2e42_ff00_0000);
/// Second Cody--Waite chunk of `ln(2)/32` (~86 bits combined).
pub(crate) const LN2_32_LO: f64 = f64::from_bits(0xbd77_1843_2a1b_0e26);
/// Third Cody--Waite chunk of `ln(2)/32` (~139 bits combined).
const LN2_32_LO2: f64 = f64::from_bits(0xba09_ff03_4254_2fc3);

/// Largest finite binary64 `x` whose `exp(x)` does not overflow (`ln(f64::MAX)`).
const EXP_OVF_THRESHOLD: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
/// Smallest binary64 `x` whose `exp(x)` may round to a non-zero subnormal (`ln(2^-1075)`).
const EXP_UDF_THRESHOLD: f64 = f64::from_bits(0xc087_4910_d52d_3052);
/// First binary64 argument whose exponential is normal (ceiling of ln(2^-1022)).
const EXP_NORMAL_THRESHOLD: f64 = f64::from_bits(0xc086_232b_dd7a_bcd2);

/// `pi / 2` high binary64 part (`core::f64::consts::FRAC_PI_2`).
pub const PI_2_HI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
/// `pi / 2` low correction (`pi/2 - PI_2_HI` to ~106 bits).
pub const PI_2_LO: f64 = f64::from_bits(0x3c91_a626_3314_5c07);

/// `1 / pi` high binary64 part (`core::f64::consts::FRAC_1_PI`).
pub const FRAC_1_PI_HI: f64 = f64::from_bits(0x3fd4_5f30_6dc9_c883);
/// `1 / pi` low correction (`1/pi - FRAC_1_PI_HI` to ~106 bits).
pub const FRAC_1_PI_LO: f64 = f64::from_bits(0xbc76_b01e_c541_7056);

const _: () = assert!((LN2_32_HI.to_bits() & ((1u64 << 20) - 1)) == 0);
const _: () = assert!(core::f64::consts::FRAC_PI_2.to_bits() == PI_2_HI.to_bits());
const _: () = assert!(core::f64::consts::FRAC_1_PI.to_bits() == FRAC_1_PI_HI.to_bits());

/// Degree-6 Sollya `fpminimax` coefficients `[c2, c3, c4, c5, c6]` for
/// `exp(r) = 1 + r + r^2 * (c2 + c3*r + c4*r^2 + c5*r^3 + c6*r^4)` on `|r| <= 0.01083043`.
const EXP_POLY6: [u64; 5] = [
    0x3fe0_0000_0000_0000, // c2 = 0.5 (exact)
    0x3fc5_5555_5554_afd0, // c3
    0x3fa5_5555_5555_34c2, // c4
    0x3f81_1115_6a7a_a42d, // c5
    0x3f56_c16f_8ee7_7865, // c6
];

/// Degree-7 Sollya `fpminimax` coefficients `[c3, c4, c5, c6, c7]` (with exact `c2 = 0.5`)
/// for `expm1(r) = r + 0.5*r^2 + r^3 * (c3 + c4*r + c5*r^2 + c6*r^3 + c7*r^4)`.
pub(crate) const EXPM1_POLY7: [u64; 5] = [
    0x3fc5_5555_5555_5555, // c3
    0x3fa5_5555_5554_f078, // c4
    0x3f81_1111_1113_0864, // c5
    0x3f56_c170_c64f_d0a9, // c6
    0x3f2a_0197_cad1_3036, // c7
];

/// Degree-9 odd Sollya `fpminimax` coefficients `[c3, c5, c7, c9]` for
/// `atan(t) = t + t^3 * (c3 + c5*t^2 + c7*t^4 + c9*t^6)` on `|t| <= 0.015626`.
const ATAN_POLY9: [u64; 4] = [
    0xbfd5_5555_5555_5555, // c3
    0x3fc9_9999_9999_2747, // c5
    0xbfc2_4924_7b9d_8966, // c7
    0x3fbc_6e4d_99f7_f65e, // c9
];

/// 32-entry exact 106-bit `(hi, lo)` table of `2^(j / 32)` for `j = 0..32`.
const EXP2_TABLE_HI_LO: [(u64, u64); 32] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3ff0_59b0_d315_8574, 0x3c8d_73e2_a475_b465),
    (0x3ff0_b558_6cf9_890f, 0x3c98_a62e_4adc_610b),
    (0x3ff1_1301_d012_5b51, 0xbc96_c510_3944_9b3a),
    (0x3ff1_72b8_3c7d_517b, 0xbc81_9041_b9d7_8a76),
    (0x3ff1_d487_3168_b9aa, 0x3c9e_016e_00a2_643c),
    (0x3ff2_387a_6e75_6238, 0x3c99_b07e_b6c7_0573),
    (0x3ff2_9e9d_f51f_dee1, 0x3c86_12e8_afad_1255),
    (0x3ff3_06fe_0a31_b715, 0x3c86_f46a_d231_82e4),
    (0x3ff3_71a7_373a_a9cb, 0xbc96_3aea_bf42_eae2),
    (0x3ff3_dea6_4c12_3422, 0x3c8a_da09_11f0_9ebc),
    (0x3ff4_4e08_6061_892d, 0x3c48_9b7a_04ef_80d0),
    (0x3ff4_bfda_d536_2a27, 0x3c7d_4397_afec_42e2),
    (0x3ff5_342b_569d_4f82, 0xbc80_7abe_1db1_3cad),
    (0x3ff5_ab07_dd48_5429, 0x3c96_324c_0546_47ad),
    (0x3ff6_247e_b03a_5585, 0xbc93_83c1_7e40_b497),
    (0x3ff6_a09e_667f_3bcd, 0xbc9b_dd34_13b2_6456),
    (0x3ff7_1f75_e8ec_5f74, 0xbc81_6e47_8688_7a99),
    (0x3ff7_a114_73eb_0187, 0xbc84_1577_ee04_992f),
    (0x3ff8_2589_994c_ce13, 0xbc9d_4c1d_d415_32d8),
    (0x3ff8_ace5_422a_a0db, 0x3c96_e9f1_5686_4b27),
    (0x3ff9_3737_b0cd_c5e5, 0xbc67_5fc7_81b5_7ebc),
    (0x3ff9_c491_82a3_f090, 0x3c7c_7c46_b071_f2be),
    (0x3ffa_5503_b23e_255d, 0xbc9d_2f6e_db8d_41e1),
    (0x3ffa_e89f_995a_d3ad, 0x3c97_a1cd_345d_cc81),
    (0x3ffb_7f76_f2fb_5e47, 0xbc75_584f_7e54_ac3b),
    (0x3ffc_199b_dd85_529c, 0x3c81_1065_8950_48dd),
    (0x3ffc_b720_dcef_9069, 0x3c75_03cb_d1e9_49db),
    (0x3ffd_5818_dcfb_a487, 0x3c82_ed02_d75b_3707),
    (0x3ffd_fc97_337b_9b5f, 0xbc91_a5cd_4f18_4b5c),
    (0x3ffe_a4af_a2a4_90da, 0xbc9e_9c23_179c_2893),
    (0x3fff_5076_5b6e_4540, 0x3c99_d3e1_2dd8_a18b),
];

/// 33-entry exact 106-bit `(hi, lo)` table of `atan(i / 32)` for `i = 0..=32`.
const ATAN_TABLE_HI_LO: [(u64, u64); 33] = [
    (0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3f9f_fd55_bba9_7625, 0xbc35_ec43_1444_912c),
    (0x3faf_f55b_b72c_fdea, 0xbc3c_934d_86d2_3f1d),
    (0x3fb7_ee18_2602_f10f, 0xbc5c_fb65_4c0c_3d98),
    (0x3fbf_d5ba_9aac_2f6e, 0xbc4c_d376_8676_0c17),
    (0x3fc3_d6ee_e8c6_626c, 0x3c66_1a3b_0ce9_281b),
    (0x3fc7_b97b_4bce_5b02, 0x3c53_47b0_b4f8_81ca),
    (0x3fcb_90d7_5292_60a2, 0x3c21_7b10_d2e0_e5ab),
    (0x3fcf_5b75_f92c_80dd, 0x3c68_ab6e_3cf7_afbd),
    (0x3fd1_8bf5_a30b_f178, 0x3c63_0ca4_748b_1bf9),
    (0x3fd3_6277_3707_ebcc, 0xbc69_63a5_44b6_72d8),
    (0x3fd5_30ad_9951_cd4a, 0xbc62_5664_8088_4082),
    (0x3fd6_f619_41e4_def1, 0xbc7c_63aa_e6f6_e918),
    (0x3fd8_b24d_394a_1b25, 0x3c7b_6d0b_a374_8fa8),
    (0x3fda_64ee_c3cc_23fd, 0xbc72_4dec_1b50_b7ff),
    (0x3fdc_0db4_c94e_c9f0, 0xbc7c_c1ce_7093_4c34),
    (0x3fdd_ac67_0561_bb4f, 0x3c7a_2b7f_222f_65e2),
    (0x3fdf_40dd_0b54_1418, 0xbc6a_3992_dc38_2a23),
    (0x3fe0_657e_94db_30d0, 0xbc7d_5b49_5f63_49e6),
    (0x3fe1_255d_9bfb_d2a9, 0xbc52_bdae_e1c0_ee35),
    (0x3fe1_e00b_abde_feb4, 0xbc59_28df_287a_668f),
    (0x3fe2_958e_5930_8e31, 0xbc70_9e73_b0c6_c087),
    (0x3fe3_45f0_1cce_37bb, 0x3c81_0211_37c7_1102),
    (0x3fe3_f13f_b89e_96f4, 0x3c7e_cf8b_4926_44f0),
    (0x3fe4_978f_a326_9ee1, 0x3c72_419a_87f2_a458),
    (0x3fe5_38f5_7b89_061f, 0xbc81_bb74_abda_520c),
    (0x3fe5_d589_8716_9b18, 0x3c60_028e_4bc5_e7ca),
    (0x3fe6_6d66_3923_e087, 0xbc76_ea6f_ebe8_bbba),
    (0x3fe7_00a7_c578_4634, 0xbc78_c34d_25aa_def6),
    (0x3fe7_8f6b_bd5d_315e, 0x3c84_06a0_8980_3740),
    (0x3fe8_19d0_b715_8a4d, 0xbc7b_f762_29d3_b917),
    (0x3fe8_9ff5_ff57_f1f8, 0xbc85_5b9a_5e17_7a1b),
    (0x3fe9_21fb_5444_2d18, 0x3c81_a626_3314_5c07),
];

/// `atan((2 j + 1) / 64)` for `j = 0..32`, as in [`ATAN_TABLE_HI_LO`].
const ATAN_ODD_HI_LO: [(u64, u64); 32] = [
    (0x3f8f_ff55_5bbb_729b, 0xbc22_20c3_9d4d_ff50),
    (0x3fa7_fb81_8430_da2a, 0xbc08_6ef8_f794_f105),
    (0x3fb3_f59f_0e7c_559d, 0x3c5a_c4ce_285d_f847),
    (0x3fbb_e39e_be6f_07c3, 0x3c5f_7b8f_29a0_5987),
    (0x3fc1_e1fa_fb04_3727, 0xbc4b_4859_14da_cf8c),
    (0x3fc5_c981_1e3e_c26a, 0xbc50_54ab_2c01_0f3d),
    (0x3fc9_a6a8_e96c_8626, 0x3c4c_f601_e7b4_348e),
    (0x3fcd_77d5_df20_5736, 0x3c6c_648d_1534_597e),
    (0x3fd0_9dc5_97d8_6362, 0x3c76_2e47_390c_b865),
    (0x3fd2_7837_2057_ef46, 0xbc70_77cd_d36d_fc81),
    (0x3fd4_4aa4_36c2_af0a, 0xbc75_d5e4_3c55_b3ba),
    (0x3fd6_1484_0309_cfe2, 0xbc7a_7257_1571_1f00),
    (0x3fd7_d560_4b63_b3f7, 0x3c76_9c88_5c2b_249a),
    (0x3fd9_8cd5_454d_6b18, 0x3c79_e6c9_88fd_0a77),
    (0x3fdb_3a91_1da6_5c6c, 0x3c7a_e187_b1ca_5040),
    (0x3fdc_de53_432c_1351, 0xbc7a_2cfa_4418_f1ad),
    (0x3fde_77eb_7f17_5a34, 0x3c70_e53d_c1bf_3435),
    (0x3fe0_039c_73c1_a40c, 0xbc8b_32c9_49c9_d593),
    (0x3fe0_c614_5b5b_43da, 0x3c59_74fa_13b5_404f),
    (0x3fe1_835a_88be_7c13, 0x3c8c_621c_ec00_c301),
    (0x3fe2_3b71_e2cc_9e6a, 0x3c6c_421c_9f38_224e),
    (0x3fe2_ee62_8406_cbca, 0x3c8c_5d5e_9ff0_cf8d),
    (0x3fe3_9c39_1cd4_171a, 0xbc82_3043_31d8_bf46),
    (0x3fe4_4506_5b79_5b56, 0xbc7f_76d0_163f_79c8),
    (0x3fe4_e8de_5bb6_ec04, 0x3c84_a33d_beb3_796c),
    (0x3fe5_87d8_1f73_2fbb, 0xbc75_e5c9_d8c5_a950),
    (0x3fe6_220d_115d_7b8e, 0xbc62_b785_350e_e8c1),
    (0x3fe6_b798_920b_3d99, 0xbc8a_8038_6188_c50e),
    (0x3fe7_4897_8fba_8e0f, 0x3c47_b2a6_1658_84a1),
    (0x3fe7_d528_289f_a093, 0x3c85_6082_1e2f_3aa9),
    (0x3fe8_5d69_576c_c2c5, 0x3c66_b66e_7fc8_b8c3),
    (0x3fe8_e17a_a99c_c05e, 0xbc7e_c182_ab04_2f61),
];

/// The Taylor expansion of `atan` about `a = i / 64`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct AtanRow {
    /// `atan(a)`, high and low part.
    angle: (f64, f64),
    /// `1 / (1 + a^2)`, high and low part.
    slope: (f64, f64),
    /// Coefficients of the powers 2 to 10.
    rest: [f64; 9],
}

/// The derivative `1 / (1 + (a + t)^2)` has coefficients `g` with
/// `(1 + a^2) g[k] + 2 a g[k - 1] + g[k - 2] = 0`.
const fn atan_rows() -> [AtanRow; 65] {
    let empty = AtanRow {
        angle: (0.0, 0.0),
        slope: (0.0, 0.0),
        rest: [0.0; 9],
    };
    let mut rows = [empty; 65];
    let mut i = 0;
    while i <= 64 {
        let (hi, lo) = if i % 2 == 0 {
            ATAN_TABLE_HI_LO[i / 2]
        } else {
            ATAN_ODD_HI_LO[i / 2]
        };
        let a = i as f64 / 64.0;
        let one = 1.0 + a * a; // exact
        let slope = 1.0 / one;
        // `one` has 13 bits, so both products with the halves of `slope` are exact.
        let top = f64::from_bits(slope.to_bits() & !0xffff);
        let left = (1.0 - top * one) - (slope - top) * one;
        let mut rest = [0.0; 9];
        let (mut before, mut last) = (0.0, slope);
        let mut k = 0;
        while k < 9 {
            let next = -(2.0 * a * last + before) / one;
            rest[k] = next / (k + 2) as f64;
            (before, last) = (last, next);
            k += 1;
        }
        rows[i] = AtanRow {
            angle: (f64::from_bits(hi), f64::from_bits(lo)),
            slope: (slope, left / one),
            rest,
        };
        i += 1;
    }
    rows
}

static ATAN_ROWS: [AtanRow; 65] = atan_rows();

/// [`EXP2_TABLE_HI_LO`] in the layouts that the lanes read.
pub(crate) static EXP2: Table32 = Table32::new(&EXP2_TABLE_HI_LO);

// Absolute margins on the unscaled significand. The compensated polynomial
// retains the low part of r^2/2 and uses the narrower margin.
const EXP_FAST_MARGIN: u64 = 0x3c00_0000_0000_0000; // 2^-63
const EXP_FINE_MARGIN: u64 = 0x3bb0_0000_0000_0000; // 2^-68

/// The low five bits of t index the table. The remaining bits give the
/// power of two. The product with LN2_32_HI is exact in this range.
#[inline(always)]
fn exp_reduce_lanes<L: Lanes>(x: L) -> (L, L, L) {
    let shift = L::splat(ROUND_SHIFT);
    let t = x.fma(L::splat(INV_LN2_32), shift);
    let kf = t - shift;
    let rh = (-kf).fma(L::splat(LN2_32_HI), x);
    let low = L::splat(LN2_32_LO);
    let r = (-kf).fma(low, rh);
    let dr = (-kf).fma(L::splat(LN2_32_LO2), (-kf).fma(low, rh - r));
    (t, r, dr)
}

/// Evaluate the degree-twelve Taylor polynomial in double-double
/// arithmetic only when the compensated result is near a midpoint.
#[inline(always)]
fn exp_series<L: Lanes>(r: L, dr: L) -> (L, L) {
    use crate::special::{dd_add, dd_mul, dd_ratio};
    let one = (L::splat(1.0), L::splat(0.0));
    let mut v = one;
    for j in (2..=12).rev() {
        let term = dd_ratio(dd_mul(v, (r, dr)), (L::splat(f64::from(j)), one.1));
        v = dd_add(one, term);
    }
    // Return expm1(r + dr) without introducing the constant term.
    dd_mul(v, (r, dr))
}

#[inline(always)]
fn exp_close<L: Lanes>(r: L, dr: L, th: L, tl: L) -> (L, L) {
    use crate::special::{dd_add, dd_mul};
    let one = (L::splat(1.0), L::splat(0.0));
    dd_mul((th, tl), dd_add(one, exp_series(r, dr)))
}

/// A refined exponential without applying the power of two. The second
/// result is the reduction word for `scale_by_bits5` or [`exp_scale_exponent`].
#[inline(always)]
pub(crate) fn exp_close_unscaled<L: Lanes + TableLanes>(x: L) -> ((L, L), L) {
    let (t, r, dr) = exp_reduce_lanes(x);
    let (th, tl) = L::lookup32(t, &EXP2);
    (exp_close(r, dr, th, tl), t)
}

#[inline(always)]
pub(crate) fn exp_scale_exponent(t: f64) -> i32 {
    ((t - ROUND_SHIFT) as i32) >> 5
}

#[inline(always)]
fn exp_refine<L: Lanes>(r: L, dr: L, th: L, tl: L) -> (L, L) {
    exp_product((th, tl), exp_reduced_polynomial(r, dr))
}

/// The fast result and its neighbors use the same reduced argument
/// as the compensated polynomial.
#[inline(always)]
fn exp_window<L: Lanes + TableLanes>(x: L, eps: L) -> (L, L, L) {
    let (t, r, dr) = exp_reduce_lanes(x);
    let rr = r * r;
    let q76 = L::splat_bits(EXPM1_POLY7[4]).fma(r, L::splat_bits(EXPM1_POLY7[3]));
    let q54 = L::splat_bits(EXPM1_POLY7[2]).fma(r, L::splat_bits(EXPM1_POLY7[1]));
    let q = q76.fma(rr, q54).fma(r, L::splat_bits(EXPM1_POLY7[0]));
    let poly_hi = rr.fma(q.fma(r, L::splat(0.5)), dr);
    let (th, tl) = L::lookup32(t, &EXP2);
    let hi = th.fma(r, th);
    let s_lo = th.fma(r, th - hi);
    let lo = s_lo + th.fma(poly_hi, tl.fma(r, tl));
    (t, hi + (lo - eps), hi + (lo + eps))
}

#[inline(always)]
fn exp_normal_checked<L: Lanes + TableLanes>(x: L) -> (L, Option<L>) {
    let (t, left, right) = exp_window(x, L::splat_bits(EXP_FAST_MARGIN));
    if left.all_equal(right) {
        return (left.scale_by_bits5(t), None);
    }
    // The rounded endpoints differ by at most one ulp. The low bit
    // of their difference selects the lanes that need refinement.
    let diff = right.sub_bits_lanes(left);
    let (_, r, dr) = exp_reduce_lanes(x);
    let (th, tl) = L::lookup32(t, &EXP2);
    let (s, e) = exp_refine(r, dr, th, tl);
    let fine = L::splat_bits(EXP_FINE_MARGIN);
    let near = (s + (e + fine)).sub_bits_lanes(s + (e - fine));
    let y = L::blend(diff, left, s).scale_by_bits5(t);
    // `near` is 0 or 1; `near.sub_bits(1)` sets the sign bit iff `near == 0`.
    let ok = near.sub_bits(1);
    if ok.all_negative() {
        (y, None)
    } else {
        (y, Some(ok))
    }
}

#[cold]
#[inline(never)]
fn exp_boundary(x: f64) -> f64 {
    fma_dispatch! {
        pub fn slow(x: f64) -> f64 => exp_boundary_inline;
    }
    slow(x)
}

/// Round a tiny exponential directly in units of 2^-1074. The reduced
/// pair has a positive normal high word and a nonoverlapping low word.
/// The latter matters only at a midpoint of the subnormal grid.
#[inline(always)]
fn exp_subnormal(hi: f64, lo: f64, m: i32) -> f64 {
    let bits = hi.to_bits();
    let shift = 1 - ((bits >> 52) as i32 + m);
    if shift <= 0 {
        return scale_pow2_exact_or_ro(hi, lo, m);
    }
    if shift > 53 {
        return 0.0;
    }
    let one = 1_u64 << 52;
    let significand = one | (bits & (one - 1));
    let whole = significand >> shift;
    let fraction = significand - (whole << shift);
    let half = 1_u64 << (shift - 1);
    let above =
        fraction > half || (fraction == half && (lo > 0.0 || (lo == 0.0 && whole & 1 != 0)));
    // A carry into bit 52 encodes the smallest normal result.
    f64::from_bits(whole + u64::from(above))
}

#[inline(always)]
fn exp_boundary_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x > EXP_OVF_THRESHOLD {
        return f64::INFINITY;
    }
    if x < EXP_UDF_THRESHOLD {
        return 0.0;
    }
    let (t, r, dr) = exp_reduce_lanes(x);
    let (th, tl) = TableLanes::lookup32(t, &EXP2);
    let (hi, lo) = exp_refine(r, dr, th, tl);
    let eps = f64::from_bits(EXP_FINE_MARGIN);
    // A subnormal midpoint lies on the unscaled binary64 grid.
    // In that case only the sign of the residual decides the last bit.
    let close = if x < EXP_NORMAL_THRESHOLD {
        lo.abs() <= eps
    } else {
        hi + (lo - eps) != hi + (lo + eps)
    };
    if close {
        return accurate::exp(x);
    }
    let m = exp_scale_exponent(t);
    if x < EXP_NORMAL_THRESHOLD {
        exp_subnormal(hi, lo, m)
    } else {
        scale_pow2_exact_or_ro(hi, lo, m)
    }
}

pub(crate) struct Exp;

impl Kernel<1> for Exp {
    const SCALAR_ON_SIMD128: bool = true;

    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        // The scalar path handles both ends of the exponent range.
        x.zero_where_below(x, EXP_UDF_THRESHOLD)
            .abs_within(706.0)
            .all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        Self::eval_checked(x).0
    }
    #[inline(always)]
    fn eval_checked<L: Lanes + TableLanes>(x: L) -> ([L; 1], Option<L>) {
        let (y, ok) = exp_normal_checked(x.zero_where_below(x, EXP_UDF_THRESHOLD));
        ([y.zero_where_below(x, EXP_UDF_THRESHOLD)], ok)
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [exp_certified(x)]
    }
}

/// Body of [`exp_certified`], inlined into the kernels that call it.
#[inline(always)]
pub(crate) fn exp_inline(x: f64) -> f64 {
    if (EXP_NORMAL_THRESHOLD..=EXP_OVF_THRESHOLD).contains(&x) {
        let (t, left, right) = exp_window(x, f64::from_bits(EXP_FAST_MARGIN));
        if left == right {
            return left.scale_by_bits5(t);
        }
    }
    exp_boundary(x)
}

fma_dispatch! {
    /// Exponential `exp(x)` over the full binary64 domain, subnormal results included,
    /// with no `libm` dependency. The certification limit is `0.502 ULP`.
    pub fn exp_certified(x: f64) -> f64
        => crate::quick::exp, without FMA crate::exp_split::exp, else exp_inline;
}

/// `out[i] = exp_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with a NaN, an
/// element above `706`, or a nonzero result below `exp(-706)` is evaluated element by
/// element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn exp_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Exp, 1>(xs, [out]);
}

/// `buf[i] = exp_certified(buf[i])`, with the same bits as [`exp_certified_slice`].
///
/// Reads each vector before writing it, so the buffer may be the input and the output.
#[inline]
pub fn exp_certified_slice_inplace(buf: &mut [f64]) {
    map_slice_inplace::<Exp>(buf);
}

/// Internal ~100-bit double-double exponential returning `(hi, lo, m)` such that
/// `exp(x) ~ (hi + lo) * 2^m` with `hi in [1, 2)` and `|lo| <= 0.5 ulp(hi)`.
///
/// Requires finite `x` with `|x| <= 750.0` (caller handles overflow/underflow).
#[inline(always)]
pub(crate) fn exp_dd_unscaled(x: f64) -> (f64, f64, i32) {
    let k = round_to_i64(x * INV_LN2_32);
    let kf = k as f64;
    let r_hi = x - kf * LN2_32_HI;
    let (p_lo, p_lo_err) = two_prod_fma(kf, LN2_32_LO);
    let (r, dr1) = two_sum(r_hi, -p_lo);
    let dr = dr1 - (p_lo_err + kf * LN2_32_LO2);

    let m = (k >> 5) as i32;
    let [th, tl] = EXP2.pairs[(k & 31) as usize];

    let c2 = f64::from_bits(EXP_POLY6[0]);
    let c3 = f64::from_bits(EXP_POLY6[1]);
    let c4 = f64::from_bits(EXP_POLY6[2]);
    let c5 = f64::from_bits(EXP_POLY6[3]);
    let c6 = f64::from_bits(EXP_POLY6[4]);

    let mut q = fma_f64(c6, r, c5);
    q = fma_f64(q, r, c4);
    q = fma_f64(q, r, c3);
    q = fma_f64(q, r, c2);
    let poly_hi = dr + (r * r) * q;

    let (pr_hi, pr_lo) = two_prod_fma(th, r);
    let (s_hi, s_lo) = fast_two_sum(th, pr_hi);
    let delta = (s_lo + pr_lo) + (tl + th * poly_hi + tl * r);
    let (hi, lo) = fast_two_sum(s_hi, delta);
    (hi, lo, m)
}

/// [`exp_dd_unscaled`] on every lane.
///
/// The reduction is the scalar multiply and subtract. The returned scale is
/// `2^m` as an ordinary factor, so a later product can multiply by it.
/// `|x|` must stay where that factor is a normal power of two.
#[inline(always)]
pub(crate) fn exp_dd_unscaled_lanes<L: Lanes + TableLanes>(x: L) -> (L, L, L) {
    let shift = L::splat(ROUND_SHIFT);
    let t = x * L::splat(INV_LN2_32) + shift;
    let kf = t - shift;
    let r_hi = x - kf * L::splat(LN2_32_HI);
    let (p_lo, p_lo_err) = kf.two_prod(L::splat(LN2_32_LO));
    let (r, dr1) = two_sum(r_hi, -p_lo);
    let dr = dr1 - (p_lo_err + kf * L::splat(LN2_32_LO2));

    let c2 = L::splat_bits(EXP_POLY6[0]);
    let c3 = L::splat_bits(EXP_POLY6[1]);
    let c4 = L::splat_bits(EXP_POLY6[2]);
    let c5 = L::splat_bits(EXP_POLY6[3]);
    let c6 = L::splat_bits(EXP_POLY6[4]);
    let q = c6.fma(r, c5).fma(r, c4).fma(r, c3).fma(r, c2);
    let poly_hi = dr + (r * r) * q;

    let (th, tl) = L::lookup32(t, &EXP2);
    let (pr_hi, pr_lo) = th.two_prod(r);
    let (s_hi, s_lo) = fast_two_sum(th, pr_hi);
    let delta = (s_lo + pr_lo) + (tl + th * poly_hi + tl * r);
    let (hi, lo) = fast_two_sum(s_hi, delta);
    let scale = L::splat(1.0).scale_by_bits5(t);
    (hi, lo, scale)
}

/// Internal ~100-bit double-double `exp(x)` for moderate `x in [-680, 680]`.
#[inline(always)]
pub(crate) fn exp_dd(x: f64) -> (f64, f64) {
    let (hi, lo, m) = exp_dd_unscaled(x);
    let scale = pow2_normal(m);
    (hi * scale, lo * scale)
}

/// `(k, (p, p_lo))` with `exp(x) = 2^(k / 32) (1 + p + p_lo)`, for `|x| <= 2048`. `p` is
/// `expm1` of the reduced argument and carries the square term of the series exactly,
/// which [`exp_dd`] does not.
#[inline(always)]
fn exp_reduce(x: f64) -> (i64, (f64, f64)) {
    let k = round_to_i64(x * INV_LN2_32);
    let kf = k as f64;
    let r_hi = x - kf * LN2_32_HI;
    let (q_lo, q_lo_err) = two_prod_fma(kf, LN2_32_LO);
    let (r, dr1) = two_sum(r_hi, -q_lo);
    let dr = dr1 - (q_lo_err + kf * LN2_32_LO2);

    (k, exp_reduced_polynomial(r, dr))
}

#[inline(always)]
fn exp_reduced_polynomial<L: Lanes>(r: L, dr: L) -> (L, L) {
    let c3 = L::splat_bits(EXPM1_POLY7[0]);
    let c4 = L::splat_bits(EXPM1_POLY7[1]);
    let c5 = L::splat_bits(EXPM1_POLY7[2]);
    let c6 = L::splat_bits(EXPM1_POLY7[3]);
    let c7 = L::splat_bits(EXPM1_POLY7[4]);

    let mut q = c7.fma(r, c6);
    q = q.fma(r, c5);
    q = q.fma(r, c4);
    q = q.fma(r, c3);
    let (h, h_lo) = (L::splat(0.5) * r).two_prod(r);
    let (p, p_err) = fast_two_sum(r, h);
    let p_lo = p_err + ((h_lo + (r * r) * (r * q)) + (dr + dr * r));
    (p, p_lo)
}

/// Unevaluated product `exp(x) = (T + T_lo) * (1 + p + p_lo)` for `|x| <= 708`, with
/// `T = 2^(k / 32)` and `p` from [`exp_reduce`].
#[inline(always)]
fn exp_split(x: f64) -> ((f64, f64), (f64, f64)) {
    let (k, p) = exp_reduce(x);
    let scale = pow2_normal((k >> 5) as i32);
    let [th, tl] = EXP2.pairs[(k & 31) as usize];
    ((th * scale, tl * scale), p)
}

/// `(T + T_lo) * (1 + p + p_lo)` as an unevaluated sum.
#[inline(always)]
fn exp_product<L: Lanes>((t, t_lo): (L, L), (p, p_lo): (L, L)) -> (L, L) {
    let (m, m_err) = t.two_prod(p);
    let m_lo = m_err + (t * p_lo + t_lo * p);
    let (s, s_lo) = fast_two_sum(t, m);
    fast_two_sum(s, s_lo + (m_lo + t_lo))
}

/// `exp(x)` as an unevaluated sum for `|x| <= 708`.
#[inline(always)]
pub(crate) fn exp_fine_dd(x: f64) -> (f64, f64) {
    let (t, p) = exp_split(x);
    exp_product(t, p)
}

/// [`exp_fine_dd`] on every lane, with the same bits.
#[inline(always)]
pub(crate) fn exp_fine_dd_lanes<L: Lanes + TableLanes>(x: L) -> (L, L) {
    let (t, p) = exp_split_lanes(x);
    exp_product(t, p)
}

/// `exp(x) = (hi + lo) * 2^m` for `|x| <= 2048`, with a relative error of about `2^-73`.
/// That of [`exp_dd_unscaled`] is `2^-62`.
#[inline(always)]
pub(crate) fn exp_fine_unscaled(x: f64) -> ((f64, f64), i32) {
    let (k, p) = exp_reduce(x);
    let [th, tl] = EXP2.pairs[(k & 31) as usize];
    (exp_product((th, tl), p), (k >> 5) as i32)
}

/// `exp(x) - 1` as an unevaluated sum for `|x| <= 708`.
#[inline(always)]
pub(crate) fn expm1_dd(x: f64) -> (f64, f64) {
    let (table, poly) = exp_split(x);
    expm1_product(table, poly)
}

/// Body of [`expm1_certified`].
#[inline(always)]
pub(crate) fn expm1_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    if x == 0.0 {
        return x;
    }
    if x > EXP_OVF_THRESHOLD {
        return f64::INFINITY;
    }
    if x < -39.0 {
        return -1.0;
    }
    if abs_f64(x) < EXPM1_TINY {
        return x;
    }
    if x >= 45.0 {
        // Here k >> 5 is at least 64. In the reduced significand the
        // subtracted unit is at most 2^-64, inside the extra margin.
        let (t, left, right) = exp_window(x, 2.0 * f64::from_bits(EXP_FAST_MARGIN));
        if left == right {
            return left.scale_by_bits5(t);
        }
        if x >= EXPM1_EXP_LIMIT {
            return exp_boundary(x);
        }
    }
    expm1_lanes(x)
}

fma_dispatch! {
    /// Cancellation-free `exp(x) - 1` across the full binary64 domain, with no `libm`
    /// dependency. The certification limit is `0.502 ULP`.
    pub fn expm1_certified(x: f64) -> f64 => crate::quick::expm1, else expm1_inline;
}

/// `2^-54`. [`expm1_inline`] returns `x` below this magnitude.
const EXPM1_TINY: f64 = 5.551_115_123_125_783e-17;

// At 80 the unit subtracted from exp(x) is less than 2^-115 of the result.
const EXPM1_EXP_LIMIT: f64 = 80.0;

/// Sign bit set on the lanes where [`expm1_inline`] uses the reduced series.
#[inline(always)]
fn expm1_fast<L: Lanes>(x: L) -> L {
    let hi = x - L::splat(EXPM1_EXP_LIMIT);
    let lo = x + L::splat(39.0);
    let mag = x.abs() - L::splat(EXPM1_TINY);
    let finite = x.abs().abs_within(100.0);
    hi.and_not(lo).and_not(mag).and(finite)
}

/// [`exp_split`] on every lane.
///
/// The reduction is the same multiply and subtract as the scalar split.
/// The power of two is a real multiply of both table parts.
/// Bit scaling is valid only near binade 1, and the table low part is smaller.
#[inline(always)]
fn exp_split_lanes<L: Lanes + TableLanes>(x: L) -> ((L, L), (L, L)) {
    let shift = L::splat(ROUND_SHIFT);
    let t = x * L::splat(INV_LN2_32) + shift;
    let kf = t - shift;
    let r_hi = x - kf * L::splat(LN2_32_HI);
    let (q_lo, q_lo_err) = kf.two_prod(L::splat(LN2_32_LO));
    let (r, dr1) = two_sum(r_hi, -q_lo);
    let dr = dr1 - (q_lo_err + kf * L::splat(LN2_32_LO2));
    (exp_scaled_table(t), exp_reduced_polynomial(r, dr))
}

#[inline(always)]
fn exp_scaled_table<L: Lanes + TableLanes>(t: L) -> (L, L) {
    let (th, tl) = L::lookup32(t, &EXP2);
    // Bit scaling is valid on a binade near 1. The table low part is far smaller,
    // so both parts take the power of two as a real multiply.
    let scale = L::splat(1.0).scale_by_bits5(t);
    (th * scale, tl * scale)
}

/// [`expm1_dd`] on every lane, with the same bits.
#[inline(always)]
pub(crate) fn expm1_dd_lanes<L: Lanes + TableLanes>(x: L) -> (L, L) {
    let (table, poly) = exp_split_lanes(x);
    expm1_product(table, poly)
}

#[inline(always)]
fn expm1_product<L: Lanes>((t, t_lo): (L, L), (p, p_lo): (L, L)) -> (L, L) {
    let (m, m_err) = t.two_prod(p);
    let m_lo = m_err + (t * p_lo + t_lo * p);
    expm1_assemble(t, t_lo, m, m_lo)
}

/// Add (T - 1) to T * expm1(r), retaining cancellation when T is near one.
#[inline(always)]
fn expm1_assemble<L: Lanes>(t: L, t_lo: L, m: L, m_lo: L) -> (L, L) {
    let (u, u_lo) = two_sum(t, -L::splat(1.0));
    let (v, v_lo) = two_sum(u, m);
    fast_two_sum(v, v_lo + (u_lo + (m_lo + t_lo)))
}

/// For |x| <= 1/32 retain both words through the cubic term. The
/// remaining series starts at x^4/24. Terms above degree ten contribute
/// less than 2^-75 times |x|, including at either endpoint.
#[inline(always)]
fn expm1_small<L: Lanes>(x: L) -> (L, L) {
    let (h, dh) = (L::splat(0.5) * x).two_prod(x);
    let xx = h + h;
    let q109 = L::splat(1.0 / 3_628_800.0).fma(x, L::splat(1.0 / 362_880.0));
    let q87 = L::splat(1.0 / 40_320.0).fma(x, L::splat(1.0 / 5040.0));
    let q65 = L::splat(1.0 / 720.0).fma(x, L::splat(1.0 / 120.0));
    let q4 = q109.fma(xx, q87).fma(xx, q65).fma(x, L::splat(1.0 / 24.0));
    // Binary64 rounds 1/6 down by 2^-54 of its exact value.
    let (u, du) = x.two_prod(L::splat(1.0 / 6.0));
    let tail = du + xx.fma(q4, u * L::splat(f64::EPSILON * 0.25));
    let (c, dc) = xx.two_prod(u);
    let dc = dc + xx.fma(tail, (dh + dh) * u);
    let (s, ds) = fast_two_sum(x, h);
    let (p, dp) = fast_two_sum(s, c);
    fast_two_sum(p, dp + (ds + (dh + dc)))
}

#[inline(always)]
fn expm1_lanes<L: Lanes + TableLanes>(x: L) -> L {
    if x.abs_within(0.03125).all_negative() {
        let (hi, lo) = expm1_small(x);
        let eps = hi.abs() * L::splat_bits(0x3bd0_0000_0000_0000); // 2^-66
        if (hi + (lo - eps)).all_equal(hi + (lo + eps)) {
            return hi;
        }
    }
    let (t, r, dr) = exp_reduce_lanes(x);
    let table = exp_scaled_table(t);
    let (hi, lo) = expm1_product(table, exp_reduced_polynomial(r, dr));
    let eps = hi.abs() * L::splat_bits(EXP_FAST_MARGIN);
    let left = hi + (lo - eps);
    let right = hi + (lo + eps);
    if left.all_equal(right) {
        return hi;
    }
    // Reuse both words of the remainder and table for the near tie.
    let (m, m_lo) = crate::special::dd_mul(table, exp_series(r, dr));
    let close = expm1_assemble(table.0, table.1, m, m_lo).0;
    // Adjacent encodings differ by one in either direction for signed results.
    L::blend(right.sub_bits_lanes(left), hi, close)
}

/// `exp(-x - x_lo)` as an unevaluated sum for `0 <= x <= 700` and `|x_lo| <= 2^-36`, with a
/// relative error of about `2^-66`. The low part reaches `2^-13` of the high one.
///
/// The reduction is that of [`exp_dd_unscaled`], with a rounded product with `LN2_32_LO`. The
/// error of that product is below `2^-76`.
#[inline(always)]
pub(crate) fn exp_neg_lanes<L: Lanes + TableLanes>(x: L, x_lo: L) -> (L, L) {
    let shift = L::splat(6_755_399_441_055_744.0);
    let t = shift - x * L::splat(INV_LN2_32);
    let kf = t - shift;
    let r_hi = -x - kf * L::splat(LN2_32_HI);
    let (r, r_err) = two_sum(r_hi, -(kf * L::splat(LN2_32_LO)));
    // exp(r + d) = 1 + r + rest
    let d = r_err - x_lo;
    let q = L::splat_bits(EXPM1_POLY7[4])
        .fma(r, L::splat_bits(EXPM1_POLY7[3]))
        .fma(r, L::splat_bits(EXPM1_POLY7[2]))
        .fma(r, L::splat_bits(EXPM1_POLY7[1]))
        .fma(r, L::splat_bits(EXPM1_POLY7[0]))
        .fma(r, L::splat(0.5));
    let rest = (r * r).fma(q, d.fma(r, d));
    let (th, tl) = TableLanes::lookup32(t, &EXP2);
    let (p, p_err) = th.two_prod(r);
    let (s, s_err) = fast_two_sum(th, p);
    let lo = (s_err + p_err) + th.fma(rest, tl.fma(r, tl));
    let scale = L::splat(1.0).scale_by_bits5(t);
    (s * scale, lo * scale)
}

struct Expm1;

impl Kernel<1> for Expm1 {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        expm1_fast(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [expm1_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [expm1_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        Self::covers(x)
    }
}

/// `out[i] = expm1_certified(xs[i])`, with the same bits.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn expm1_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Expm1, 1>(xs, [out]);
}

/// [`expm1_certified_slice`] over chunks on the thread pool.
///
/// The chunks do not overlap, so the bits match the serial slice.
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn expm1_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_slice_parallel::<Expm1>(xs, out);
}

#[inline(always)]
fn atan_unit_hi_lo(x: f64) -> (f64, f64) {
    let c3 = f64::from_bits(ATAN_POLY9[0]);
    let c5 = f64::from_bits(ATAN_POLY9[1]);
    let c7 = f64::from_bits(ATAN_POLY9[2]);
    let c9 = f64::from_bits(ATAN_POLY9[3]);

    if x <= 0.015_625 {
        let w = x * x;
        let mut q = fma_f64(c9, w, c7);
        q = fma_f64(q, w, c5);
        q = fma_f64(q, w, c3);
        return (x, (x * w) * q);
    }

    let i = round_to_i64(x * 32.0) as usize;
    let a = (i as f64) * (1.0 / 32.0);
    let num = x - a;
    let (p_hi, p_lo) = two_prod_fma(x, a);
    let (d_hi, d_lo1) = two_sum(1.0, p_hi);
    let d_lo = d_lo1 + p_lo;

    let t_hi = num / d_hi;
    let (q_hi, q_lo) = two_prod_fma(t_hi, d_hi);
    let t_lo = (((num - q_hi) - q_lo) - t_hi * d_lo) / d_hi;

    let w = t_hi * t_hi;
    let mut q = fma_f64(c9, w, c7);
    q = fma_f64(q, w, c5);
    q = fma_f64(q, w, c3);
    let poly_tail = (t_hi * w) * q;

    let (ah_bits, al_bits) = ATAN_TABLE_HI_LO[i];
    let (s, e) = two_sum(f64::from_bits(ah_bits), t_hi);
    let lo = (e + f64::from_bits(al_bits)) + (t_lo + poly_tail);
    fast_two_sum(s, lo)
}

#[inline(always)]
fn atan_inv_hi_lo(x: f64) -> (f64, f64) {
    if x > 1.0e200 {
        return (1.0 / x, 0.0);
    }
    let u_hi = 1.0 / x;
    let (p_hi, p_lo) = two_prod_fma(u_hi, x);
    let u_lo = ((1.0 - p_hi) - p_lo) / x;
    let (a_hi, a_lo) = atan_unit_hi_lo(u_hi);
    let corr = u_lo / (1.0 + u_hi * u_hi);
    two_sum(a_hi, a_lo + corr)
}

#[inline(always)]
fn mul_hi_lo(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
    let (p_hi, p_lo) = two_prod_fma(a_hi, b_hi);
    let lo = p_lo + (a_hi * b_lo + a_lo * b_hi);
    two_sum(p_hi, lo)
}

/// `atan(x)` for `2e-10 <= x <= 1e18` as an unevaluated sum.
#[inline(always)]
pub(crate) fn atan_dd(x: f64) -> (f64, f64) {
    if x < 1.0e-8 {
        return (x, -((x * x) * (x * (1.0 / 3.0))));
    }
    if x <= 1.0 {
        return atan_unit_hi_lo(x);
    }
    let (a_hi, a_lo) = atan_inv_hi_lo(x);
    let (w_hi, w_lo) = two_sum(PI_2_HI, -a_hi);
    (w_hi, w_lo + (PI_2_LO - a_lo))
}

/// Body of [`atan_certified`].
#[inline(always)]
pub(crate) fn atan_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    let ax = abs_f64(x);
    if ax < 2.0e-10 {
        return x;
    }
    if ax > 1.0e18 {
        return copysign_f64(PI_2_HI, x);
    }
    let (hi, lo) = atan_dd(ax);
    copysign_f64(hi + lo, x)
}

fma_dispatch! {
    /// Arctangent `atan(x)` over the full binary64 domain, with no `libm` dependency.
    /// The largest error found is `0.501 ULP`.
    pub fn atan_certified(x: f64) -> f64 => crate::quick::atan, else atan_inline;
}

const fn atan_table_head() -> [(u64, u64); 32] {
    let mut out = [(0, 0); 32];
    let mut i = 0;
    while i < 32 {
        out[i] = ATAN_TABLE_HI_LO[i];
        i += 1;
    }
    out
}

/// The first 32 entries of [`ATAN_TABLE_HI_LO`]. Index 32 is the tie at `31.5 / 32`.
static ATAN32: Table32 = Table32::new(&atan_table_head());

/// Largest `|x|` whose `round(x * 32)` stays below 32.
const ATAN_FAST_END: f64 = 0.984_375;

/// Smallest positive value whose reciprocal is strictly below [`ATAN_FAST_END`].
const ATAN_INV_MIN: f64 = f64::from_bits(0x3ff0_4104_1041_0411);

const ATAN_INV_PREV: f64 = f64::from_bits(ATAN_INV_MIN.to_bits() - 1);

const _: () = assert!((1.0 / ATAN_INV_MIN) < ATAN_FAST_END);
const _: () = assert!((1.0 / ATAN_INV_PREV) >= ATAN_FAST_END);

#[inline(always)]
fn atan_fast<L: Lanes>(x: L) -> L {
    let end = f64::from_bits(ATAN_FAST_END.to_bits() - 1);
    x.abs().abs_within(end)
}

/// Sign bit set where [`atan_inline`] does not need the 33rd table entry.
#[inline(always)]
fn atan_domain<L: Lanes>(x: L) -> L {
    let ax = x.abs();
    let not_nan = ax.sub_bits(0x7ff0_0000_0000_0001);
    let huge = sign_not(ax.abs_within(1.0e18)).and(not_nan);
    let u = L::splat(1.0) / ax;
    let inverse = atan_fast(u).and(ax.abs_within(1.0e18)).and(not_nan);
    sign_or(sign_or(atan_fast(x), huge), inverse)
}

/// [`atan_unit_hi_lo`] on a non-negative lane, as the unrounded pair.
#[inline(always)]
fn atan_unit_dd<L: Lanes + TableLanes>(ax: L) -> (L, L) {
    let c3 = L::splat_bits(ATAN_POLY9[0]);
    let c5 = L::splat_bits(ATAN_POLY9[1]);
    let c7 = L::splat_bits(ATAN_POLY9[2]);
    let c9 = L::splat_bits(ATAN_POLY9[3]);
    let w = ax * ax;
    let q = c9.fma(w, c7).fma(w, c5).fma(w, c3);
    let poly_lo = (ax * w) * q;

    let shift = L::splat(ROUND_SHIFT);
    let t = ax * L::splat(32.0) + shift;
    let a = (t - shift) * L::splat(1.0 / 32.0);
    let num = ax - a;
    let (p_hi, p_lo) = ax.two_prod(a);
    let (d_hi, d_lo1) = two_sum(L::splat(1.0), p_hi);
    let d_lo = d_lo1 + p_lo;
    let t_hi = num / d_hi;
    let (q_hi, q_lo) = t_hi.two_prod(d_hi);
    let t_lo = (((num - q_hi) - q_lo) - t_hi * d_lo) / d_hi;
    let tw = t_hi * t_hi;
    let tq = c9.fma(tw, c7).fma(tw, c5).fma(tw, c3);
    let (ah, al) = L::lookup32(t, &ATAN32);
    let (s, e) = two_sum(ah, t_hi);
    let acc = (e + al) + (t_lo + (t_hi * tw) * tq);
    let (table_hi, table_lo) = fast_two_sum(s, acc);
    let poly_bit = ax.abs_within(0.015_625).shr_bits::<63>();
    (
        L::blend(poly_bit, table_hi, ax),
        L::blend(poly_bit, table_lo, poly_lo),
    )
}

/// [`atan_unit_hi_lo`] on a non-negative lane, then one rounding.
#[inline(always)]
fn atan_positive_lanes<L: Lanes + TableLanes>(ax: L) -> L {
    let (hi, lo) = atan_unit_dd(ax);
    hi + lo
}

/// [`atan_inv_hi_lo`] followed by the `pi/2` subtraction, for `ax` whose
/// reciprocal sits in the 32-entry table.
#[inline(always)]
fn atan_inv_rounded<L: Lanes + TableLanes>(ax: L) -> L {
    let u_hi = L::splat(1.0) / ax;
    let (p_hi, p_lo) = u_hi.two_prod(ax);
    let u_lo = ((L::splat(1.0) - p_hi) - p_lo) / ax;
    let (a_hi, a_lo) = atan_unit_dd(u_hi);
    let corr = u_lo / (L::splat(1.0) + u_hi * u_hi);
    let (b_hi, b_lo) = two_sum(a_hi, a_lo + corr);
    let (w_hi, w_lo) = two_sum(L::splat(PI_2_HI), -b_hi);
    w_hi + (w_lo + (L::splat(PI_2_LO) - b_lo))
}

/// [`atan_unit_hi_lo`] where `round(ax * 32)` is 32, so the lookup would alias entry 0.
///
/// `ax` is non-negative and the tiny polynomial does not apply. The pair is unrounded.
#[inline(always)]
fn atan_index32_dd<L: Lanes + TableLanes>(ax: L) -> (L, L) {
    let c3 = L::splat_bits(ATAN_POLY9[0]);
    let c5 = L::splat_bits(ATAN_POLY9[1]);
    let c7 = L::splat_bits(ATAN_POLY9[2]);
    let c9 = L::splat_bits(ATAN_POLY9[3]);
    let shift = L::splat(ROUND_SHIFT);
    let t = ax * L::splat(32.0) + shift;
    let a = (t - shift) * L::splat(1.0 / 32.0);
    let num = ax - a;
    let (p_hi, p_lo) = ax.two_prod(a);
    let (d_hi, d_lo1) = two_sum(L::splat(1.0), p_hi);
    let d_lo = d_lo1 + p_lo;
    let t_hi = num / d_hi;
    let (q_hi, q_lo) = t_hi.two_prod(d_hi);
    let t_lo = (((num - q_hi) - q_lo) - t_hi * d_lo) / d_hi;
    let tw = t_hi * t_hi;
    let tq = c9.fma(tw, c7).fma(tw, c5).fma(tw, c3);
    let ah = L::splat_bits(ATAN_TABLE_HI_LO[32].0);
    let al = L::splat_bits(ATAN_TABLE_HI_LO[32].1);
    let (s, e) = two_sum(ah, t_hi);
    let acc = (e + al) + (t_lo + (t_hi * tw) * tq);
    fast_two_sum(s, acc)
}

/// The 33rd table entry, rounded once, with the sign of `x`.
#[inline(always)]
fn atan_index32_signed<L: Lanes + TableLanes>(x: L) -> L {
    let (hi, lo) = atan_index32_dd(x.abs());
    (hi + lo).negate_by_bit(x, 63)
}

/// Reciprocal reduction through the 33rd entry, for `1 < ax < ATAN_INV_MIN`.
#[inline(always)]
fn atan_gap_inv_signed<L: Lanes + TableLanes>(x: L) -> L {
    let ax = x.abs();
    let u_hi = L::splat(1.0) / ax;
    let (p_hi, p_lo) = u_hi.two_prod(ax);
    let u_lo = ((L::splat(1.0) - p_hi) - p_lo) / ax;
    let (a_hi, a_lo) = atan_index32_dd(u_hi);
    let corr = u_lo / (L::splat(1.0) + u_hi * u_hi);
    let (b_hi, b_lo) = two_sum(a_hi, a_lo + corr);
    let (w_hi, w_lo) = two_sum(L::splat(PI_2_HI), -b_hi);
    let mag = w_hi + (w_lo + (L::splat(PI_2_LO) - b_lo));
    mag.negate_by_bit(x, 63)
}

/// Sign bit set on the half-open band that needs [`ATAN_TABLE_HI_LO`] entry 32.
#[inline(always)]
fn atan_gap_mask<L: Lanes>(x: L) -> L {
    let ax = x.abs();
    let not_nan = ax.sub_bits(0x7ff0_0000_0000_0001);
    let below_end = ax.abs_within(f64::from_bits(ATAN_FAST_END.to_bits() - 1));
    let below_inv = ax.abs_within(ATAN_INV_PREV);
    sign_not(below_end).and(below_inv).and(not_nan)
}

/// [`atan_inline`] on the 33rd-entry band.
///
/// A vector on one side of 1 skips the other side.
#[inline(always)]
fn atan_gap_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let ax = x.abs();
    if ax.abs_within(1.0).all_negative() {
        return atan_index32_signed(x);
    }
    if sign_not(ax.abs_within(1.0)).all_negative() {
        return atan_gap_inv_signed(x);
    }
    let direct = atan_index32_signed(x);
    let inv = atan_gap_inv_signed(x);
    L::blend(ax.abs_within(1.0).shr_bits::<63>(), inv, direct)
}

#[inline(always)]
fn atan_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let cubic_end = f64::from_bits(1.0e-8_f64.to_bits() - 1);
    let ident_end = f64::from_bits(2.0e-10_f64.to_bits() - 1);
    let cubic = x - (x * x) * (x * L::splat(1.0 / 3.0));
    let ident_bit = x.abs().abs_within(ident_end).shr_bits::<63>();
    let small = L::blend(ident_bit, cubic, x);
    let wide = atan_positive_lanes(x.abs()).negate_by_bit(x, 63);
    let small_bit = x.abs().abs_within(cubic_end).shr_bits::<63>();
    L::blend(small_bit, wide, small)
}

/// [`atan_inline`] on every lane that [`atan_domain`] accepts.
///
/// A vector that lies entirely inside one branch skips the other branches.
/// The 33rd table entry is [`AtanGap`], not this body.
#[inline(always)]
fn atan_wide<L: Lanes + TableLanes>(x: L) -> L {
    if atan_fast(x).all_negative() {
        return atan_lanes(x);
    }
    let ax = x.abs();
    let not_nan = ax.sub_bits(0x7ff0_0000_0000_0001);
    let huge = sign_not(ax.abs_within(1.0e18)).and(not_nan);
    if huge.all_negative() {
        return L::splat(PI_2_HI).negate_by_bit(x, 63);
    }
    let inverse = sign_not(ax.abs_within(ATAN_INV_PREV)).and(ax.abs_within(1.0e18));
    if inverse.all_negative() {
        return atan_inv_rounded(ax).negate_by_bit(x, 63);
    }
    let direct = atan_lanes(x);
    let inv = atan_inv_rounded(ax).negate_by_bit(x, 63);
    let pi = L::splat(PI_2_HI).negate_by_bit(x, 63);
    let y = L::blend(atan_fast(x).shr_bits::<63>(), inv, direct);
    L::blend(huge.shr_bits::<63>(), y, pi)
}

/// `|x|` below the 32-entry table, including the tiny-argument shortcuts.
struct AtanDirect;

impl Kernel<1> for AtanDirect {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        atan_fast(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [atan_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [atan_certified(x)]
    }
}

#[inline(always)]
fn atan_outer_mask<L: Lanes>(x: L) -> L {
    let ax = x.abs();
    let not_nan = ax.sub_bits(0x7ff0_0000_0000_0001);
    sign_not(ax.abs_within(ATAN_INV_PREV)).and(not_nan)
}

/// Reciprocal reduction, or the infinite result past `1e18`.
#[inline(always)]
fn atan_outer_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let ax = x.abs();
    let not_nan = ax.sub_bits(0x7ff0_0000_0000_0001);
    let huge = sign_not(ax.abs_within(1.0e18)).and(not_nan);
    if huge.all_negative() {
        return L::splat(PI_2_HI).negate_by_bit(x, 63);
    }
    let inv = atan_inv_rounded(ax).negate_by_bit(x, 63);
    if sign_not(huge).all_negative() {
        return inv;
    }
    L::blend(
        huge.shr_bits::<63>(),
        inv,
        L::splat(PI_2_HI).negate_by_bit(x, 63),
    )
}

struct AtanOuter;

impl Kernel<1> for AtanOuter {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        atan_outer_mask(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [atan_outer_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [atan_certified(x)]
    }
}

struct AtanGap;

impl Kernel<1> for AtanGap {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        atan_gap_mask(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [atan_gap_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [atan_certified(x)]
    }
}

struct Atan;

impl Kernel<1> for Atan {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        atan_domain(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [atan_wide(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [atan_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        atan_domain(x).is_sign_negative()
    }
}

/// `out[i] = atan_certified(xs[i])`, with the same bits.
///
/// Magnitudes from `0.984375` up to `1.015873015873016`, not including the
/// upper end, use the 33rd table entry. Every other finite argument uses the
/// 32-entry table or the reciprocal reduction.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn atan_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice_switch::<AtanDirect, AtanOuter, AtanGap, Atan>(xs, out);
}

/// [`atan_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn atan_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_switch_parallel::<AtanDirect, AtanOuter, AtanGap, Atan>(xs, out);
}

/// Largest `|x|` whose inner `asin`/`acos` ratio stays inside the 32-entry arctangent table.
///
/// The next float produces a ratio of `0.984375`, which the vector table does not hold.
const ASIN_DIRECT_MAX: f64 = f64::from_bits(0x3fe6_72d4_5595_636f);

/// Largest `|x|` with `x^2 < 0.5`; its inner ratio `|x| / sqrt(1 - x^2)` stays below 1,
/// and the next float's outer ratio `sqrt(1 - x^2) / |x|` stays below 1.
const HALF_SQRT2_LO: f64 = f64::from_bits(0x3fe6_a09e_667f_3bcc);

/// Smallest `|x|` whose outer `asin`/`acos` ratio stays inside the 32-entry arctangent table.
const ASIN_OUTER_MIN: f64 = f64::from_bits(0x3fe6_ce0c_87b4_3442);

/// Largest `f64` strictly below `1.0` (`1.0 - 2^-53`), excluding `|x| = 1` from SIMD division.
const ONE_PREV: f64 = f64::from_bits(0x3fef_ffff_ffff_ffff);

#[inline(always)]
fn dd_sqrt<L: Lanes>(m_hi: L, m_lo: L) -> (L, L) {
    let r = m_hi.sqrt();
    let (sq, sq_lo) = r.two_prod(r);
    let r_lo = ((m_hi - sq) + (m_lo - sq_lo)) / (r + r);
    fast_two_sum(r, r_lo)
}

/// Double-double `|x| / sqrt(1 - x^2)` for `0 <= |x| <= HALF_SQRT2_LO`.
#[inline(always)]
fn dd_inner_ratio<L: Lanes>(ax: L) -> (L, L) {
    let (p_hi, p_lo) = ax.two_prod(ax);
    let (m_hi, m_e) = fast_two_sum(L::splat(1.0), -p_hi);
    let (r_hi, r_lo) = dd_sqrt(m_hi, m_e - p_lo);
    let t_hi = ax / r_hi;
    let t_lo = ((-t_hi).fma(r_hi, ax) - t_hi * r_lo) / r_hi;
    (t_hi, t_lo)
}

/// Double-double `sqrt((1 - |x|)(1 + |x|)) / |x|` for `HALF_SQRT2_LO < |x| < 1`.
#[inline(always)]
fn dd_outer_ratio<L: Lanes>(ax: L) -> (L, L) {
    let d = L::splat(1.0) - ax;
    let (s_hi, s_lo) = fast_two_sum(L::splat(1.0), ax);
    let (m_hi, m_e) = d.two_prod(s_hi);
    let (r_hi, r_lo) = dd_sqrt(m_hi, d.fma(s_lo, m_e));
    let t_hi = r_hi / ax;
    let t_lo = ((-t_hi).fma(ax, r_hi) + r_lo) / ax;
    (t_hi, t_lo)
}

/// Fold first-order tangent residual `t_lo / (1 + t_hi^2)` into `(a_hi, a_lo) = atan(t_hi)`.
#[inline(always)]
fn atan_dd_with_residual<L: Lanes>(a_hi: L, a_lo: L, t_hi: L, t_lo: L) -> (L, L) {
    let corr = t_lo / t_hi.fma(t_hi, L::splat(1.0));
    fast_two_sum(a_hi, a_lo + corr)
}

#[inline(always)]
fn asin_finish_outer<L: Lanes>(x: L, b_hi: L, b_lo: L) -> L {
    let (s, e) = fast_two_sum(L::splat(PI_2_HI), -b_hi);
    (s + ((e + L::splat(PI_2_LO)) - b_lo)).negate_by_bit(x, 63)
}

#[inline(always)]
fn acos_finish_inner<L: Lanes>(x: L, b_hi: L, b_lo: L) -> L {
    let signed_hi = (-b_hi).negate_by_bit(x, 63);
    let signed_lo = (-b_lo).negate_by_bit(x, 63);
    let (s, e) = fast_two_sum(L::splat(PI_2_HI), signed_hi);
    s + ((e + L::splat(PI_2_LO)) + signed_lo)
}

#[inline(always)]
fn acos_finish_outer<L: Lanes>(x: L, b_hi: L, b_lo: L) -> L {
    let (s, e) = fast_two_sum(L::splat(2.0 * PI_2_HI), -b_hi);
    let neg = s + ((e + L::splat(2.0 * PI_2_LO)) - b_lo);
    L::blend(x.shr_bits::<63>(), b_hi, neg)
}

/// Body of [`crate::siam::asin_certified`].
#[inline(always)]
pub(crate) fn asin_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    let ax = abs_f64(x);
    if ax >= 1.0 {
        if ax == 1.0 {
            return copysign_f64(PI_2_HI, x);
        }
        return f64::NAN;
    }
    if ax <= HALF_SQRT2_LO {
        let (t_hi, t_lo) = dd_inner_ratio(ax);
        let (a_hi, a_lo) = atan_unit_hi_lo(t_hi);
        let (b_hi, _) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
        b_hi.negate_by_bit(x, 63)
    } else {
        let (t_hi, t_lo) = dd_outer_ratio(ax);
        let (a_hi, a_lo) = atan_unit_hi_lo(t_hi);
        let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
        asin_finish_outer(x, b_hi, b_lo)
    }
}

/// Body of [`crate::siam::acos_certified`].
#[inline(always)]
pub(crate) fn acos_inline(x: f64) -> f64 {
    if x.is_nan() {
        return quiet_nan(x);
    }
    let ax = abs_f64(x);
    if ax >= 1.0 {
        if x == 1.0 {
            return 0.0;
        }
        if x == -1.0 {
            return 2.0 * PI_2_HI;
        }
        return f64::NAN;
    }
    if ax <= HALF_SQRT2_LO {
        let (t_hi, t_lo) = dd_inner_ratio(ax);
        let (a_hi, a_lo) = atan_unit_hi_lo(t_hi);
        let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
        acos_finish_inner(x, b_hi, b_lo)
    } else {
        let (t_hi, t_lo) = dd_outer_ratio(ax);
        let (a_hi, a_lo) = atan_unit_hi_lo(t_hi);
        let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
        acos_finish_outer(x, b_hi, b_lo)
    }
}

#[inline(always)]
fn asin_direct_mask<L: Lanes>(x: L) -> L {
    x.abs().abs_within(ASIN_DIRECT_MAX)
}

#[inline(always)]
fn asin_outer_class<L: Lanes>(x: L) -> L {
    let ax = x.abs();
    let prev = f64::from_bits(ASIN_OUTER_MIN.to_bits() - 1);
    sign_not(ax.abs_within(prev)).and(ax.abs_within(ONE_PREV))
}

/// `|x|` strictly between the 32-entry inner band and the 32-entry outer band.
#[inline(always)]
fn asin_gap_mask<L: Lanes>(x: L) -> L {
    let ax = x.abs();
    let above = sign_not(ax.abs_within(ASIN_DIRECT_MAX));
    let below = ax.abs_within(f64::from_bits(ASIN_OUTER_MIN.to_bits() - 1));
    above.and(below)
}

#[inline(always)]
fn asin_domain<L: Lanes>(x: L) -> L {
    sign_or(asin_direct_mask(x), asin_outer_class(x))
}

#[inline(always)]
fn asin_inner_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let (t_hi, t_lo) = dd_inner_ratio(x.abs());
    let (a_hi, a_lo) = atan_unit_dd(t_hi);
    let (b_hi, _) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
    b_hi.negate_by_bit(x, 63)
}

#[inline(always)]
fn asin_outer_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let (t_hi, t_lo) = dd_outer_ratio(x.abs());
    let (a_hi, a_lo) = atan_unit_dd(t_hi);
    let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
    asin_finish_outer(x, b_hi, b_lo)
}

#[inline(always)]
fn asin_gap_inner<L: Lanes + TableLanes>(x: L) -> L {
    let (t_hi, t_lo) = dd_inner_ratio(x.abs());
    let (a_hi, a_lo) = atan_index32_dd(t_hi);
    let (b_hi, _) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
    b_hi.negate_by_bit(x, 63)
}

#[inline(always)]
fn asin_gap_outer<L: Lanes + TableLanes>(x: L) -> L {
    let (t_hi, t_lo) = dd_outer_ratio(x.abs());
    let (a_hi, a_lo) = atan_index32_dd(t_hi);
    let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
    asin_finish_outer(x, b_hi, b_lo)
}

#[inline(always)]
fn asin_gap_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let is_inner = x.abs().abs_within(HALF_SQRT2_LO);
    if is_inner.all_negative() {
        return asin_gap_inner(x);
    }
    if sign_not(is_inner).all_negative() {
        return asin_gap_outer(x);
    }
    let inner = asin_gap_inner(x);
    let outer = asin_gap_outer(x);
    L::blend(is_inner.shr_bits::<63>(), outer, inner)
}

/// [`asin_certified`] on every lane covered by [`asin_domain`].
#[inline(always)]
fn asin_wide<L: Lanes + TableLanes>(x: L) -> L {
    let is_inner = asin_direct_mask(x);
    if is_inner.all_negative() {
        return asin_inner_lanes(x);
    }
    if asin_outer_class(x).all_negative() {
        return asin_outer_lanes(x);
    }
    let inner = asin_inner_lanes(x);
    let outer = asin_outer_lanes(x);
    L::blend(is_inner.shr_bits::<63>(), outer, inner)
}

struct AsinSmall;

impl Kernel<1> for AsinSmall {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        asin_direct_mask(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [asin_inner_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::asin_certified(x)]
    }
}

struct AsinOuter;

impl Kernel<1> for AsinOuter {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        asin_outer_class(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [asin_outer_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::asin_certified(x)]
    }
}

struct AsinGap;

impl Kernel<1> for AsinGap {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        asin_gap_mask(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [asin_gap_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::asin_certified(x)]
    }
}

struct Asin;

impl Kernel<1> for Asin {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        asin_domain(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [asin_wide(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::asin_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        asin_domain(x).is_sign_negative()
    }
}

/// `out[i] = asin_certified(xs[i])`, with the same bits.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn asin_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice_switch::<AsinSmall, AsinOuter, AsinGap, Asin>(xs, out);
}

/// [`asin_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn asin_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_switch_parallel::<AsinSmall, AsinOuter, AsinGap, Asin>(xs, out);
}

#[inline(always)]
fn acos_inner_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let (t_hi, t_lo) = dd_inner_ratio(x.abs());
    let (a_hi, a_lo) = atan_unit_dd(t_hi);
    let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
    acos_finish_inner(x, b_hi, b_lo)
}

#[inline(always)]
fn acos_outer_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let (t_hi, t_lo) = dd_outer_ratio(x.abs());
    let (a_hi, a_lo) = atan_unit_dd(t_hi);
    let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
    acos_finish_outer(x, b_hi, b_lo)
}

#[inline(always)]
fn acos_gap_inner<L: Lanes + TableLanes>(x: L) -> L {
    let (t_hi, t_lo) = dd_inner_ratio(x.abs());
    let (a_hi, a_lo) = atan_index32_dd(t_hi);
    let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
    acos_finish_inner(x, b_hi, b_lo)
}

#[inline(always)]
fn acos_gap_outer<L: Lanes + TableLanes>(x: L) -> L {
    let (t_hi, t_lo) = dd_outer_ratio(x.abs());
    let (a_hi, a_lo) = atan_index32_dd(t_hi);
    let (b_hi, b_lo) = atan_dd_with_residual(a_hi, a_lo, t_hi, t_lo);
    acos_finish_outer(x, b_hi, b_lo)
}

#[inline(always)]
fn acos_gap_lanes<L: Lanes + TableLanes>(x: L) -> L {
    let is_inner = x.abs().abs_within(HALF_SQRT2_LO);
    if is_inner.all_negative() {
        return acos_gap_inner(x);
    }
    if sign_not(is_inner).all_negative() {
        return acos_gap_outer(x);
    }
    let inner = acos_gap_inner(x);
    let outer = acos_gap_outer(x);
    L::blend(is_inner.shr_bits::<63>(), outer, inner)
}

/// [`acos_certified`] on every lane covered by [`asin_domain`].
#[inline(always)]
fn acos_wide<L: Lanes + TableLanes>(x: L) -> L {
    let is_inner = asin_direct_mask(x);
    if is_inner.all_negative() {
        return acos_inner_lanes(x);
    }
    if asin_outer_class(x).all_negative() {
        return acos_outer_lanes(x);
    }
    let inner = acos_inner_lanes(x);
    let outer = acos_outer_lanes(x);
    L::blend(is_inner.shr_bits::<63>(), outer, inner)
}

struct AcosSmall;

impl Kernel<1> for AcosSmall {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        asin_direct_mask(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [acos_inner_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::acos_certified(x)]
    }
}

struct AcosOuter;

impl Kernel<1> for AcosOuter {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        asin_outer_class(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [acos_outer_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::acos_certified(x)]
    }
}

struct AcosGap;

impl Kernel<1> for AcosGap {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        asin_gap_mask(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [acos_gap_lanes(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::acos_certified(x)]
    }
}

struct Acos;

impl Kernel<1> for Acos {
    const SEPARATE: bool = true;
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        asin_domain(x).all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(x: L) -> [L; 1] {
        [acos_wide(x)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::acos_certified(x)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        asin_domain(x).is_sign_negative()
    }
}

/// `out[i] = acos_certified(xs[i])`, with the same bits.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn acos_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice_switch::<AcosSmall, AcosOuter, AcosGap, Acos>(xs, out);
}

/// [`acos_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn acos_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_switch_parallel::<AcosSmall, AcosOuter, AcosGap, Acos>(xs, out);
}

#[inline(always)]
fn atan2_ratio(y: f64, x: f64) -> f64 {
    let (a, b) = (abs_f64(y), abs_f64(x));
    if a > b { b / a } else { a / b }
}

// Add the quadrant before the last rounding. For |y| > |x| the
// magnitude is pi/2 +/- a. Otherwise it is a or pi - a.
#[inline(always)]
fn atan2_quadrant(a: (f64, f64), swapped: bool, left: bool) -> (f64, f64) {
    if !swapped && !left {
        return two_sum(a.0, a.1);
    }
    let k = if swapped { 1.0 } else { 2.0 };
    let (hi, err) = two_sum(k * PI_2_HI, if swapped && left { a.0 } else { -a.0 });
    let low = if swapped && left { a.1 } else { -a.1 };
    two_sum(hi, (err + low) + k * PI_2_LO)
}

// Near a rounding midpoint reduce the original operands about a = i/32.
// The reduced argument is at most 1/64. The alternating series through
// z^17 leaves at most |z|^19 / 19. The table carries both parts of atan(a).
#[cold]
fn atan2_refine(n: f64, d: f64, ratio: f64) -> (f64, f64) {
    let i = round_to_i64(ratio * 32.0) as usize;
    let a = (i as f64) * (1.0 / 32.0);
    let num = fma_f64(-a, d, n);
    let (p, pe) = two_prod_fma(a, n);
    let (den, de) = two_sum(d, p);
    let z = num / den;
    let zl = (fma_f64(-z, den, num) - z * (de + pe)) / den;
    let (w, wl) = mul_hi_lo(z, zl, z, zl);
    let (mut h, mut l) = (0.0, 0.0);
    for j in (1..=8).rev() {
        let odd = (2 * j + 1) as f64;
        let sign = if j & 1 == 0 { 1.0 } else { -1.0 };
        let c = sign / odd;
        let cl = fma_f64(-c, odd, sign) / odd;
        let (m, ml) = mul_hi_lo(h, l, w, wl);
        let (s, e) = two_sum(c, m);
        (h, l) = two_sum(s, (e + cl) + ml);
    }
    let (z3, z3l) = mul_hi_lo(z, zl, w, wl);
    let (tail, rem) = mul_hi_lo(z3, z3l, h, l);
    let (t, err) = two_sum(z, tail);
    let (ah, al) = ATAN_TABLE_HI_LO[i];
    let (s, e) = two_sum(f64::from_bits(ah), t);
    two_sum(s, ((e + f64::from_bits(al)) + (err + zl)) + rem)
}

// Below 2^-60 the cubic correction is smaller than the separation
// between a non-tied binary64 quotient and a rounding midpoint. At a
// subnormal midpoint the positive angle is strictly below the ratio.
// Scaling both terms lets the FMA distinguish an exact tie from a
// residual that would otherwise underflow to zero.
#[inline(always)]
fn atan2_tiny(n: f64, d: f64, q: f64) -> f64 {
    if q > 0.0 && q <= f64::MIN_POSITIVE {
        let scale = pow2_normal(64);
        let mid = q * scale - pow2_normal(-1011);
        if fma_f64(mid, d, -(n * scale)) == 0.0 {
            return q.next_down();
        }
    }
    q
}

// Finite inputs, x != 0. Retain the error of the division before
// rounding the angle. The scale keeps both the FMA residual and the
// denominator of the refined reduction in the normal range.
#[inline(always)]
fn atan2_finish(y: f64, x: f64, q: f64, angle: (f64, f64)) -> f64 {
    let (ay, ax) = (abs_f64(y), abs_f64(x));
    let swapped = ay > ax;
    let left = x < 0.0;
    let (mut n, mut d) = if swapped { (ax, ay) } else { (ay, ax) };
    if q < pow2_normal(-60) {
        let a = if swapped {
            PI_2_HI
        } else if left {
            core::f64::consts::PI
        } else {
            atan2_tiny(n, d, q)
        };
        return copysign_f64(a, y);
    }
    if d < pow2_normal(-500) {
        n *= pow2_normal(600);
        d *= pow2_normal(600);
    } else if d > pow2_normal(500) {
        n *= pow2_normal(-600);
        d *= pow2_normal(-600);
    }
    let dq = fma_f64(-q, d, n) / d;
    let corrected = (angle.0, angle.1 + dq / (1.0 + q * q));
    let (hi, lo) = atan2_quadrant(corrected, swapped, left);
    let gap = if lo < 0.0 {
        hi - hi.next_down()
    } else {
        hi.next_up() - hi
    };
    let value = if abs_f64(lo) >= 0.49 * gap {
        let refined = atan2_refine(n, d, q);
        atan2_quadrant(refined, swapped, left).0
    } else {
        hi
    };
    copysign_f64(value, y)
}

static PI_HI: [u64; 2] = [0, (2.0 * PI_2_HI).to_bits()];
static PI_LO: [u64; 2] = [0, (2.0 * PI_2_LO).to_bits()];

/// A quadrant turns the angle `a` of the first octant into `base + a` or `base - a`.
#[repr(C, align(32))]
struct Quadrant {
    base: (f64, f64),
    sign: u64,
}

/// Bit 0 of the index is `|y| > |x|`, bit 1 is `x < 0`.
static QUADRANTS: [Quadrant; 4] = [
    Quadrant {
        base: (0.0, 0.0),
        sign: 0,
    },
    Quadrant {
        base: (PI_2_HI, PI_2_LO),
        sign: 1 << 63,
    },
    Quadrant {
        base: (2.0 * PI_2_HI, 2.0 * PI_2_LO),
        sign: 1 << 63,
    },
    Quadrant {
        base: (PI_2_HI, PI_2_LO),
        sign: 0,
    },
];

/// A midpoint is near when a low part larger by this factor would round to a neighbour.
const MIDPOINT_BAND: f64 = 1.0 + 1.0 / 512.0;

/// Four-quadrant arctangent of ordinary operands, with one rounding.
///
/// The operands are reduced about `a = i / 32`, and `atan(z) + atan(a)` joins the multiple of
/// `pi / 2` before the sum is rounded. The series through `z^11` leaves `|z|^13 / 13` with
/// `|z| <= 1 / 63`, below `2^-74` of `z`. Its other terms are rounded in binary64 and stay
/// below `2^-65` of the angle. The band next to a midpoint is four times wider than that.
struct Atan2;

impl Kernel2 for Atan2 {
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(y: L, x: L) -> (L, L) {
        const SMALLEST: u64 = (1023 - 900) << 52;
        const LARGEST: u64 = (1023 + 900) << 52;
        const FLATTEST: u64 = (1023 - 27) << 52;
        const LAST: f64 = 31.0 / 32.0;
        let (ay, ax) = (y.abs(), x.abs());
        // Bit patterns order the magnitudes, with NaN and infinity above every number.
        let swapped = ax.sub_bits_lanes(ay).shr_bits::<63>();
        let left = x.shr_bits::<63>();
        let larger = L::blend(swapped, ax, ay);
        let inside = larger.sub_bits(SMALLEST).ult_bit(LARGEST - SMALLEST);
        // A lane left to the scalar path computes with ones and raises no exception.
        let one = L::splat(1.0);
        let d = L::blend(inside, one, larger);
        let n = L::blend(inside, one, L::blend(swapped, ay, ax));
        let q = n / d;
        let steep = q
            .sub_bits(FLATTEST)
            .ult_bit(1.0_f64.to_bits() + 1 - FLATTEST);
        let ordinary = inside.and(steep);

        let nearest = L::blend(q.ult_bit(LAST.to_bits()), L::splat(LAST), q);
        let shift = L::splat(6_755_399_441_055_744.0);
        let index = nearest.fma(L::splat(32.0), shift);
        let a = (index - shift) * L::splat(1.0 / 32.0);
        let num = (-a).fma(d, n);
        let (p, p_low) = a.two_prod(n);
        let (den, den_low) = fast_two_sum(d, p);
        let r = one / den;
        let z = num * r;
        let z_low = ((-z).fma(den, num) - z * (den_low + p_low)) * r;
        let w = z * z;
        let head = w.fma(L::splat(1.0 / 5.0), L::splat(-1.0 / 3.0));
        let tail = w.fma(L::splat(-1.0 / 11.0), L::splat(1.0 / 9.0));
        let series = (w * w).fma(w.fma(tail, L::splat(-1.0 / 7.0)), head);
        let rest = (z * w).fma(series, z_low);

        let (ah, al) = L::lookup32(index, &ATAN32);
        let turned = swapped.add_bits(left);
        let base = L::blend(swapped, L::pick(left, &PI_HI), L::splat(PI_2_HI));
        let base_low = L::blend(swapped, L::pick(left, &PI_LO), L::splat(PI_2_LO));
        // Each sum starts from zero or from its largest term.
        let (s, e) = fast_two_sum(base, ah.negate_by_bit(turned, 0));
        let (t, f) = fast_two_sum(s, z.negate_by_bit(turned, 0));
        let low = (rest + al).negate_by_bit(turned, 0) + ((e + f) + base_low);
        let (hi, lo) = fast_two_sum(t, low);
        let moved = hi + lo * L::splat(MIDPOINT_BAND);
        let settled = moved.sub_bits_lanes(hi).ult_bit(1);
        (hi.negate_by_bit(y, 63), ordinary.and(settled))
    }
    #[inline(always)]
    fn scalar(y: f64, x: f64) -> f64 {
        crate::siam::atan2_certified(y, x)
    }
}

/// The angle that [`Atan2`] gives, from the Taylor expansion about `a = i / 64`.
///
/// One operand at a time a table row costs less than a second division. The power 11 leaves
/// `2^-77 / 11`, below `2^-73` of the angle, and rounding stays below `2^-65` of it.
#[inline(always)]
pub(crate) fn atan2_expanded(y: f64, x: f64) -> Option<f64> {
    let (ay, ax) = (abs_f64(y), abs_f64(x));
    let swapped = ay > ax;
    // One of the two limits refuses a NaN, which the selections below drop.
    if !(ay < pow2_normal(900) && ax < pow2_normal(900)) {
        return None;
    }
    let n = if ay < ax { ay } else { ax };
    let d = if ay > ax { ay } else { ax };
    if !(d > pow2_normal(-900) && n > d * pow2_normal(-27)) {
        return None;
    }
    let r = 1.0 / d;
    let q = n * r;
    let shift = 6_755_399_441_055_744.0;
    let index = fma_f64(q, 64.0, shift);
    let row = &ATAN_ROWS[(index.to_bits() & 127) as usize];
    let t = q - (index - shift) * (1.0 / 64.0);
    let q_low = fma_f64(-q, d, n) * r;
    let c = &row.rest;
    let w = t * t;
    let v = w * w;
    let (c2, c4) = (fma_f64(t, c[1], c[0]), fma_f64(t, c[3], c[2]));
    let (c6, c8) = (fma_f64(t, c[5], c[4]), fma_f64(t, c[7], c[6]));
    let curve = fma_f64(v, fma_f64(v, c[8], fma_f64(w, c8, c6)), fma_f64(w, c4, c2));
    let line = t * row.slope.0;
    let line_low = fma_f64(t, row.slope.0, -line);
    let slope = fma_f64(2.0 * t, c[0], row.slope.0);
    let rest = fma_f64(
        w,
        curve,
        fma_f64(q_low, slope, fma_f64(t, row.slope.1, line_low)),
    );

    let quadrant = &QUADRANTS[usize::from(swapped) + 2 * usize::from(x < 0.0)];
    let turn = |v: f64| f64::from_bits(v.to_bits() ^ quadrant.sign);
    // Each sum starts from zero or from its largest term.
    let (s, e) = fast_two_sum(quadrant.base.0, turn(row.angle.0));
    let (z, f) = fast_two_sum(s, turn(line));
    let low = turn(rest + row.angle.1) + ((e + f) + quadrant.base.1);
    let (hi, lo) = fast_two_sum(z, low);
    (hi + lo * MIDPOINT_BAND == hi).then(|| copysign_f64(hi, y))
}

#[inline(always)]
pub(crate) fn atan2_careful(y: f64, x: f64) -> f64 {
    let q = atan2_ratio(y, x);
    atan2_finish(y, x, q, atan_unit_hi_lo(q))
}

/// `out[i] = atan2_certified(ys[i], xs[i])`, with the same bits.
///
/// A lane on an axis, near a rounding midpoint or without a finite value takes the scalar
/// path and leaves the other lanes unchanged.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn atan2_certified_slice(ys: &[f64], xs: &[f64], out: &mut [f64]) {
    assert!(
        ys.len() == xs.len() && ys.len() == out.len(),
        "slice lengths differ"
    );
    map_slice2::<Atan2>(ys, xs, out);
}

/// [`atan2_certified_slice`] with the same bits. Threads of the pool share a slice that takes
/// long.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn atan2_certified_slice_parallel(ys: &[f64], xs: &[f64], out: &mut [f64]) {
    assert!(
        ys.len() == xs.len() && ys.len() == out.len(),
        "slice lengths differ"
    );
    crate::shared::for_numbers(out, |at, out| {
        let part = at..at + out.len();
        atan2_certified_slice(&ys[part.clone()], &xs[part], out);
    });
}

/// Body of [`half_minus_atan_over_pi`].
#[inline(always)]
fn half_minus_atan_over_pi_inline(t: f64) -> f64 {
    if t.is_nan() {
        return quiet_nan(t);
    }
    if t == f64::INFINITY {
        return 0.0;
    }
    if t == f64::NEG_INFINITY {
        return 1.0;
    }
    if t > 1.0 {
        if t > 1.0e150 {
            let t_s = t * pow2_normal(-512);
            let q_s = FRAC_1_PI_HI / t_s;
            let (p_hi, p_lo) = two_prod_fma(q_s, t_s);
            let rem_s = (((FRAC_1_PI_HI - p_hi) - p_lo) + FRAC_1_PI_LO) / t_s;
            return scale_pow2_exact_or_ro(q_s, rem_s, -512);
        }
        let (a_hi, a_lo) = atan_inv_hi_lo(t);
        let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
        return p_hi + p_lo;
    }
    if t < -1.0 {
        if t < -1.0e18 {
            return 1.0;
        }
        let (a_hi, a_lo) = atan_inv_hi_lo(-t);
        let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
        let (s_hi, s_lo) = two_sum(1.0, -p_hi);
        return s_hi + (s_lo - p_lo);
    }
    if t == 0.0 {
        return 0.5;
    }
    let (mut a_hi, mut a_lo) = atan_unit_hi_lo(abs_f64(t));
    if t < 0.0 {
        a_hi = -a_hi;
        a_lo = -a_lo;
    }
    let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
    let (s_hi, s_lo) = two_sum(0.5, -p_hi);
    s_hi + (s_lo - p_lo)
}

fma_dispatch! {
    /// Cauchy upper tail `0.5 - atan(t) / pi` over the full binary64 domain.
    ///
    /// For `t > 1` it evaluates `atan(1 / t) / pi` in double-double (scaled by `2^-512`
    /// for `t > 1e150`), so it keeps the 13 or more digits that the subtraction loses
    /// at extreme ACAT test statistics (`t ~ 1e15..f64::MAX`). The largest error found
    /// is `0.501 ULP`.
    pub fn half_minus_atan_over_pi(t: f64) -> f64 => half_minus_atan_over_pi_inline;
}

/// Cancellation-free probability complement `1.0 - sum(probs)` using compensated [`Sum2`].
///
/// Accumulates `1.0 - p_0 - p_1 - ...` in ~106-bit compensated arithmetic across
/// all slice lengths without prematurely rounding `sum(probs)` to binary64, so
/// `sum(probs) = 1 - eps` preserves full accuracy even for `eps << 2^-53`.
#[inline]
#[must_use]
pub fn one_minus_sum(probs: &[f64]) -> f64 {
    if probs.len() >= 16 {
        let mut a0 = Sum2::from_value(1.0);
        let mut a1 = Sum2::new();
        let mut a2 = Sum2::new();
        let mut a3 = Sum2::new();
        let (chunks, remainder) = probs.as_chunks::<4>();
        for chunk in chunks {
            a0.step(-chunk[0]);
            a1.step(-chunk[1]);
            a2.step(-chunk[2]);
            a3.step(-chunk[3]);
        }
        for &p in remainder {
            a0.step(-p);
        }
        a0.join(a1);
        a2.join(a3);
        a0.join(a2);
        return complement(a0, probs);
    }
    let mut acc = Sum2::from_value(1.0);
    for &p in probs {
        acc.step(-p);
    }
    complement(acc, probs)
}

/// The value of the running sum `acc`, or that of the exact sum where it is not finite.
#[inline]
fn complement(acc: Sum2, probs: &[f64]) -> f64 {
    let value = acc.value();
    if value.is_finite() {
        return value;
    }
    let terms = probs.iter().map(|&p| [-1.0, p, 1.0]);
    exact_sum_of(core::iter::once([1.0; 3]).chain(terms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expm1_resolves_cancellation_and_large_midpoints() {
        // MPFR, rounded directly to binary64 on either side of zero and above 45.
        let cases = [
            (0x4046_8110_8cf0_9f31, 0x43fe_8dc1_3377_b22f),
            (0x3f88_eddb_ca7e_ec0e, 0x3f89_14db_a5c1_5d29),
            (0x3f7a_788d_52f2_f8e1, 0x3f7a_8e7f_1726_c9ef),
            (0xbf86_8550_921b_4096, 0xbf86_65bb_47a3_3127),
            (0xbf79_30fc_b91f_ef0a, 0xbf79_1d32_4795_e1eb),
        ];
        let x: [f64; 16] = core::array::from_fn(|i| f64::from_bits(cases[i % cases.len()].0));
        let mut values = [0.0; 16];
        expm1_certified_slice(&x, &mut values);
        for (i, (&arg, &y)) in x.iter().zip(&values).enumerate() {
            let expected = cases[i % cases.len()].1;
            assert_eq!(expm1_certified(arg).to_bits(), expected);
            assert_eq!(y.to_bits(), expected);
        }
    }
    use crate::lanes::check_limits;

    fn atan_scalar_domain(x: f64) -> bool {
        if x.is_nan() {
            return false;
        }
        let ax = abs_f64(x);
        if ax < ATAN_FAST_END {
            return true;
        }
        if ax > 1.0e18 || ax.is_infinite() {
            return true;
        }
        let u = 1.0 / ax;
        u < ATAN_FAST_END && ax <= 1.0e18
    }

    fn asin_scalar_domain(x: f64) -> bool {
        let ax = abs_f64(x);
        ax <= ASIN_DIRECT_MAX || (ASIN_OUTER_MIN..=ONE_PREV).contains(&ax)
    }

    fn acos_scalar_domain(x: f64) -> bool {
        asin_scalar_domain(x)
    }

    #[test]
    fn exp_dd_lanes_match_the_scalar_split() {
        let mut xs = alloc::vec::Vec::new();
        for i in 0..4000 {
            xs.push((i as f64) * 0.34 - 680.0);
        }
        xs.extend_from_slice(&[0.0, -0.0, 1.0, -1.0, 0.25, -0.25, -256.0, -576.0, -676.0]);
        for x in xs {
            let (hi, lo, m) = exp_dd_unscaled(x);
            let (h2, l2, scale) = exp_dd_unscaled_lanes(x);
            assert_eq!(hi.to_bits(), h2.to_bits(), "hi {x:e}");
            assert_eq!(lo.to_bits(), l2.to_bits(), "lo {x:e}");
            assert_eq!(pow2_normal(m).to_bits(), scale.to_bits(), "scale {x:e}");
        }
    }

    #[test]
    fn exp_lanes_cover_their_interval() {
        let limits = [706.0, 709.0, EXP_UDF_THRESHOLD, EXP_OVF_THRESHOLD];
        check_limits::<Exp, 1>(&limits, |x| x < EXP_UDF_THRESHOLD || x.abs() <= 706.0);
    }

    #[test]
    fn ln1p_slice_matches_scalar() {
        let limits = [-0.5, 1.0e6, LN1P_SMALL, 0.0, -1.0, 1.0];
        check_limits::<Ln1p, 1>(&limits, |t| (-0.5..=1.0e6).contains(&t) && t != 0.0);
        let xs = [
            -0.5,
            -0.1,
            -1.0e-8,
            1.0e-8,
            LN1P_SMALL,
            0.1,
            1.0,
            10.0,
            1.0e6,
            -1.0,
            0.0,
            -0.0,
            f64::NAN,
        ];
        let mut out = [0.0; 13];
        ln1p_certified_slice(&xs, &mut out);
        for (x, y) in xs.iter().zip(out.iter()) {
            assert_eq!(y.to_bits(), ln1p_certified(*x).to_bits(), "{x:e}");
        }
    }

    #[test]
    fn atan2_keeps_the_division_residual_and_rounds_subnormal_ties_down() {
        use crate::siam::atan2_certified;
        // At 100 and 200 decimal digits the half angle begins
        // 1.3985557427228890703028609004e-9. Rounding y/x first
        // moves it to the other side of a binary64 midpoint.
        let y = 0.5 * f64::from_bits(0x5725_c47e_c12d_175d);
        let x = f64::from_bits(0x58dc_fda4_88a5_3e5a);
        let expected = f64::from_bits(0x3e18_06e9_c7cb_4dbc);
        for scale in [pow2_normal(-1000), 1.0, pow2_normal(600)] {
            for sign in [-1.0, 1.0] {
                let v = atan2_certified(sign * y * scale, x * scale);
                assert_eq!(0.5 * v, sign * expected);
            }
        }
        assert_eq!(
            (0.5 * atan_certified(y / x)).to_bits(),
            expected.to_bits() + 1
        );
        for k in [1, 3, 5, 7, (1_u64 << 53) - 1] {
            let tiny = f64::from_bits(k);
            assert_eq!(atan2_certified(tiny, 2.0).to_bits(), k / 2);
            assert_eq!(
                atan2_certified(-tiny, 2.0).to_bits(),
                (-f64::from_bits(k / 2)).to_bits()
            );
        }
        let mut out = [0.0; 65];
        atan2_certified_slice(&[y; 65], &[x; 65], &mut out);
        assert_eq!(out, [2.0 * expected; 65]);
    }

    #[test]
    fn one_division_gives_the_angle_of_the_refined_path() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut unsettled = 0;
        const COUNT: usize = 400_000;
        for k in 0..COUNT {
            let fraction = |bits: u64| f64::from_bits((bits >> 12) | 0x3ff0_0000_0000_0000);
            // Ratios of all sizes up to 2^-26, then those next to the table steps.
            let x = fraction(next()) * pow2_normal((next() % 1600) as i32 - 800);
            let ratio = if k % 2 == 0 {
                fraction(next()) * pow2_normal(-((next() % 26) as i32) - 1)
            } else {
                ((next() % 65) as f64 + 1.0e-9 * (fraction(next()) - 1.5)) * (1.0 / 64.0)
            };
            let (a, b) = if next() % 2 == 0 {
                (x * ratio, x)
            } else {
                (x, x * ratio)
            };
            let y = if next() % 2 == 0 { a } else { -a };
            let x = if next() % 2 == 0 { b } else { -b };
            let (angle, settled) = Atan2::eval(y, x);
            let expected = atan2_careful(y, x).to_bits();
            if let Some(angle) = atan2_expanded(y, x) {
                assert_eq!(angle.to_bits(), expected, "{y:e} {x:e}");
            }
            if settled.to_bits() == 0 {
                unsettled += 1;
            } else {
                assert_eq!(
                    angle.to_bits(),
                    atan2_careful(y, x).to_bits(),
                    "{y:e} {x:e}"
                );
            }
        }
        // Rows on an axis and those next to a midpoint are rare.
        assert!(unsettled < COUNT / 20, "{unsettled}");
    }

    #[test]
    fn atan2_slice_matches_scalar() {
        let ys = [
            0.0,
            -0.0,
            0.5,
            -0.4,
            1.0,
            -1.0,
            0.1,
            f64::NAN,
            1.0,
            -2.0,
            1.0,
            f64::INFINITY,
            -0.0,
        ];
        let xs = [
            1.0,
            2.0,
            1.0,
            3.0,
            -1.0,
            -4.0,
            0.0,
            1.0,
            f64::INFINITY,
            0.5,
            f64::NAN,
            1.0,
            1.0,
        ];
        let mut out = [0.0; 13];
        atan2_certified_slice(&ys, &xs, &mut out);
        for i in 0..ys.len() {
            assert_eq!(
                out[i].to_bits(),
                crate::siam::atan2_certified(ys[i], xs[i]).to_bits(),
                "{} {}",
                ys[i],
                xs[i]
            );
        }
        let mut wide_y = [0.2; 40];
        let mut wide_x = [0.7; 40];
        wide_y[3] = -0.3;
        wide_x[7] = -2.0;
        wide_y[8] = f64::NAN;
        let mut wide = [0.0; 40];
        atan2_certified_slice(&wide_y, &wide_x, &mut wide);
        for i in 0..wide_y.len() {
            assert_eq!(
                wide[i].to_bits(),
                crate::siam::atan2_certified(wide_y[i], wide_x[i]).to_bits()
            );
        }
    }

    #[test]
    fn asin_acos_slices_match_scalar() {
        let limits = [
            ASIN_DIRECT_MAX,
            HALF_SQRT2_LO,
            ASIN_OUTER_MIN,
            ONE_PREV,
            1.0,
        ];
        check_limits::<Asin, 1>(&limits, asin_scalar_domain);
        check_limits::<Acos, 1>(&limits, acos_scalar_domain);
        let xs = [
            -1.0,
            -ONE_PREV,
            -0.5,
            -0.2,
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            0.05,
            0.25,
            0.5,
            HALF_SQRT2_LO,
            HALF_SQRT2_LO.next_up(),
            0.9,
            ONE_PREV,
            1.0,
            1.1,
            f64::NAN,
        ];
        let mut a = [0.0; 18];
        let mut c = [0.0; 18];
        asin_certified_slice(&xs, &mut a);
        acos_certified_slice(&xs, &mut c);
        for (i, x) in xs.iter().enumerate() {
            assert_eq!(
                a[i].to_bits(),
                crate::siam::asin_certified(*x).to_bits(),
                "asin {x}"
            );
            assert_eq!(
                c[i].to_bits(),
                crate::siam::acos_certified(*x).to_bits(),
                "acos {x}"
            );
        }
        // Class bounds are one float wide. Walk a window on each side.
        let mut edge = alloc::vec::Vec::new();
        for base in [ASIN_DIRECT_MAX, HALF_SQRT2_LO, ASIN_OUTER_MIN, ONE_PREV] {
            let mut x = base;
            for _ in 0..64 {
                x = x.next_down();
            }
            for _ in 0..128 {
                edge.push(x);
                edge.push(-x);
                x = x.next_up();
            }
        }
        let mut ao = alloc::vec![0.0; edge.len()];
        let mut co = alloc::vec![0.0; edge.len()];
        asin_certified_slice(&edge, &mut ao);
        acos_certified_slice(&edge, &mut co);
        for (i, x) in edge.iter().enumerate() {
            assert_eq!(
                ao[i].to_bits(),
                crate::siam::asin_certified(*x).to_bits(),
                "asin edge {x:e}"
            );
            assert_eq!(
                co[i].to_bits(),
                crate::siam::acos_certified(*x).to_bits(),
                "acos edge {x:e}"
            );
        }
    }

    #[test]
    fn acos_and_asin_keep_double_double_residuals() {
        // cos(100 deg) = -0.17364817766693033. Exact acos(cos(100 deg)) rounds to
        // 0x3ffbecde5da115a9 (100.0 deg in radians). Dropping the reduction residual
        // before atan shifts the result by 1 ULP.
        let cos_100_deg = crate::circular::cos_certified(100.0_f64.to_radians());
        let expected_100_deg = 0x3ffb_ecde_5da1_15a9_u64;
        assert_eq!(
            crate::siam::acos_certified(cos_100_deg).to_bits(),
            expected_100_deg
        );
        let mut out = [0.0; 17];
        acos_certified_slice(&[cos_100_deg; 17], &mut out);
        assert_eq!(out.map(f64::to_bits), [expected_100_deg; 17]);

        // Zero and subnormals preserve sign on asin and land on exact pi/2 on acos.
        assert_eq!(
            crate::siam::asin_certified(0.0).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            crate::siam::asin_certified(-0.0).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            crate::siam::acos_certified(0.0).to_bits(),
            PI_2_HI.to_bits()
        );
        assert_eq!(
            crate::siam::acos_certified(-0.0).to_bits(),
            PI_2_HI.to_bits()
        );
        let tiny = f64::from_bits(1);
        assert_eq!(crate::siam::asin_certified(tiny).to_bits(), tiny.to_bits());
        assert_eq!(
            crate::siam::asin_certified(-tiny).to_bits(),
            (-tiny).to_bits()
        );
    }

    #[test]
    fn atan_slice_matches_scalar() {
        let limits = [
            ATAN_FAST_END,
            ATAN_INV_MIN,
            0.015_625,
            1.0e-8,
            2.0e-10,
            0.5,
            -0.5,
            1.0e18,
            2.0,
        ];
        check_limits::<Atan, 1>(&limits, atan_scalar_domain);
        let xs = [
            0.0,
            -0.0,
            1.0e-12,
            -1.0e-12,
            1.0e-9,
            -3.0e-9,
            0.01,
            0.015_625,
            0.02,
            0.5,
            -0.5,
            0.9,
            -0.9,
            ATAN_FAST_END,
            1.0,
            2.0,
            f64::NAN,
            f64::INFINITY,
        ];
        let mut out = [0.0; 18];
        atan_certified_slice(&xs, &mut out);
        for (x, y) in xs.iter().zip(out.iter()) {
            assert_eq!(y.to_bits(), atan_certified(*x).to_bits(), "{x:e}");
        }
        // A whole vector on each side of the 33rd entry, plus the tie at 1.
        let mut band = alloc::vec::Vec::new();
        for seed in [1.0, ATAN_FAST_END, ATAN_INV_PREV, 1.01] {
            band.extend(core::iter::repeat_n(seed, 40));
            band.extend(core::iter::repeat_n(-seed, 40));
            let mut x = seed;
            for _ in 0..16 {
                x = x.next_up();
                band.push(x);
                band.push(-x);
            }
            x = seed;
            for _ in 0..16 {
                x = x.next_down();
                band.push(x);
                band.push(-x);
            }
        }
        let mut bout = alloc::vec![0.0; band.len()];
        atan_certified_slice(&band, &mut bout);
        for (x, y) in band.iter().zip(bout.iter()) {
            assert_eq!(y.to_bits(), atan_certified(*x).to_bits(), "gap {x:e}");
        }
    }

    #[test]
    fn expm1_slice_matches_scalar() {
        let limits = [-39.0, 45.0, 80.0, EXPM1_TINY, 0.015625, 1.0, -1.0, 20.0];
        check_limits::<Expm1, 1>(&limits, |x| {
            (-39.0..80.0).contains(&x) && x.abs() >= EXPM1_TINY
        });
        let mut xs = alloc::vec::Vec::new();
        let mut v = -39.0_f64;
        while v < 80.0 {
            xs.push(v);
            v = if v == 0.0 { EXPM1_TINY } else { v * 1.7 + 0.01 };
            if xs.len() > 200 {
                break;
            }
        }
        for i in 0..=280 {
            xs.push(45.0 + f64::from(i) * 0.125);
        }
        for i in -512..=512 {
            xs.push(f64::from(i) / 16384.0);
        }
        for k in [-0.03125_f64, 0.03125] {
            for delta in [-1_i64, 0, 1] {
                let x = f64::from_bits(k.to_bits().wrapping_add_signed(delta));
                xs.extend_from_slice(&[x; 32]);
                xs.extend_from_slice(&[1.0, x, -1.0, x]);
            }
        }
        xs.extend_from_slice(&[0.0, -0.0, f64::NAN, f64::INFINITY, -80.0, 50.0]);
        for i in 0..1000 {
            xs.push((i - 500) as f64 * 0.01);
        }
        let mut out = alloc::vec![0.0; xs.len()];
        expm1_certified_slice(&xs, &mut out);
        for (x, y) in xs.iter().zip(out.iter()) {
            assert_eq!(y.to_bits(), expm1_certified(*x).to_bits(), "{x:e}");
        }
        expm1_certified_slice_parallel(&xs, &mut out);
        for (x, y) in xs.iter().zip(out.iter()) {
            assert_eq!(y.to_bits(), expm1_certified(*x).to_bits(), "par {x:e}");
        }
    }

    /// Also if the lengths differ only in a part that another thread would compute.
    #[cfg(feature = "std")]
    #[test]
    fn parallel_slices_panic_if_the_lengths_differ() {
        let panics = |call: &mut dyn FnMut()| {
            let call = std::panic::AssertUnwindSafe(call);
            std::panic::catch_unwind(call).is_err()
        };
        for (inputs, outputs) in [(5000, 5001), (5000, 9000), (9000, 5000), (3, 4)] {
            let (xs, mut out) = (alloc::vec![0.5; inputs], alloc::vec![0.0; outputs]);
            for slice in [
                ln1p_certified_slice_parallel,
                expm1_certified_slice_parallel,
                atan_certified_slice_parallel,
                asin_certified_slice_parallel,
                acos_certified_slice_parallel,
            ] {
                assert!(panics(&mut || slice(&xs, &mut out)), "{inputs} {outputs}");
            }
            assert!(panics(&mut || atan2_certified_slice_parallel(
                &xs, &xs, &mut out
            )));
            let ys = alloc::vec![0.5; outputs];
            assert!(panics(&mut || atan2_certified_slice_parallel(
                &ys, &xs, &mut out
            )));
            assert!(out.iter().all(|&y| y == 0.0));
        }
    }

    #[test]
    fn elementary_slices_match_scalar_on_a_fine_grid() {
        fn grid(lo: f64, hi: f64, n: usize) -> alloc::vec::Vec<f64> {
            (0..n)
                .map(|i| lo + (hi - lo) * (i as f64) / (n as f64))
                .collect()
        }
        let check = |xs: &[f64], scalar: fn(f64) -> f64, slice: fn(&[f64], &mut [f64])| {
            let mut out = alloc::vec![0.0; xs.len()];
            slice(xs, &mut out);
            for (x, y) in xs.iter().zip(out.iter()) {
                assert_eq!(y.to_bits(), scalar(*x).to_bits(), "{x:e}");
            }
        };
        let n = 2048;
        let wide = 4096;
        check(
            &grid(-20.0, 20.0, n),
            expm1_certified,
            expm1_certified_slice,
        );
        check(
            &grid(-20.0, 20.0, n),
            expm1_certified,
            expm1_certified_slice_parallel,
        );
        check(&grid(-0.5, 10.0, n), ln1p_certified, ln1p_certified_slice);
        check(
            &grid(-10.0, 10.0, wide),
            atan_certified,
            atan_certified_slice,
        );
        check(
            &grid(-10.0, 10.0, wide),
            atan_certified,
            atan_certified_slice_parallel,
        );
        check(
            &grid(-1.0, 1.0, wide),
            crate::siam::asin_certified,
            asin_certified_slice,
        );
        check(
            &grid(-1.0, 1.0, wide),
            crate::siam::asin_certified,
            asin_certified_slice_parallel,
        );
        check(
            &grid(-1.0, 1.0, wide),
            crate::siam::acos_certified,
            acos_certified_slice,
        );
        check(
            &grid(-1.0, 1.0, wide),
            crate::siam::acos_certified,
            acos_certified_slice_parallel,
        );
        let ys = grid(-2.0, 2.0, n);
        let xs = grid(0.05, 3.0, n);
        let mut out = alloc::vec![0.0; n];
        atan2_certified_slice(&ys, &xs, &mut out);
        for i in 0..n {
            assert_eq!(
                out[i].to_bits(),
                crate::siam::atan2_certified(ys[i], xs[i]).to_bits(),
                "{} {}",
                ys[i],
                xs[i]
            );
        }
        let neg_x = grid(-3.0, -0.05, n);
        let cross = grid(-2.0, 2.0, n);
        atan2_certified_slice(&ys, &neg_x, &mut out);
        for i in 0..n {
            assert_eq!(
                out[i].to_bits(),
                crate::siam::atan2_certified(ys[i], neg_x[i]).to_bits(),
                "neg {} {}",
                ys[i],
                neg_x[i]
            );
        }
        atan2_certified_slice(&cross, &cross, &mut out);
        for i in 0..n {
            assert_eq!(
                out[i].to_bits(),
                crate::siam::atan2_certified(cross[i], cross[i]).to_bits(),
                "diag {}",
                cross[i]
            );
        }
        let specials_y = [0.0, -0.0, 1.0, -1.0, f64::INFINITY, f64::NAN, 0.0];
        let specials_x = [0.0, -0.0, -2.0, 0.0, f64::INFINITY, 1.0, f64::NAN];
        let mut sout = [0.0; 7];
        atan2_certified_slice(&specials_y, &specials_x, &mut sout);
        for i in 0..7 {
            assert_eq!(
                sout[i].to_bits(),
                crate::siam::atan2_certified(specials_y[i], specials_x[i]).to_bits(),
                "special {i}"
            );
        }
    }

    /// The conditions under which [`ln_dd`] and [`ln_tail`] lose nothing before the series.
    #[test]
    fn ln_table_reduces_the_argument_exactly() {
        let on_grid = |v: f64, bits: i32| (v * pow2_normal(bits)).fract() == 0.0;
        assert!(on_grid(LN2_42_HI, 42));
        for (i, &(inv, l_hi, l_lo)) in (0u64..).zip(&LN_TABLE) {
            let (l_hi, l_lo) = (f64::from_bits(l_hi), f64::from_bits(l_lo));
            assert!(on_grid(inv, 8) && on_grid(l_hi, 42), "row {i}");
            assert!((l_hi + l_lo + inv.ln()).abs() <= 1e-16, "row {i}");

            let first = 0x3fe6_0000_0000_0000 + (i << 45);
            for bits in [first, first + 0x1555_5555_5555, first + 0x1fff_ffff_ffff] {
                // z * inv - 1 = exact * 2^-unit
                let unit = 1083 - (bits >> 52) as i32;
                let significand = (bits & 0x000f_ffff_ffff_ffff | 0x0010_0000_0000_0000) as i64;
                let exact = significand * (inv * 256.0) as i64 - (1 << unit);
                let r = ln_argument(f64::from_bits(bits), inv);
                assert_eq!((r * pow2_normal(unit)) as i64, exact, "row {i}");
                assert!(r.abs() <= 0.007_812_5, "row {i}");
                assert!(l_hi.abs() > r.abs() || (inv, l_hi) == (1.0, 0.0), "row {i}");
            }
        }
    }

    #[test]
    fn ln_certified_matches_std_ln_within_two_ulps() {
        let pts = [
            1.0e-300,
            1.0e-310, // subnormal
            0.5,
            0.999_999_999,
            1.0,
            1.000_000_001,
            core::f64::consts::E,
            10.0,
            1.0e100,
            1.0e300,
        ];
        for x in pts {
            let got = ln_certified(x);
            let exp = x.ln();
            let err = (got - exp).abs();
            let tol = 4.0 * f64::EPSILON * exp.abs().max(1.0e-300);
            assert!(
                err <= tol,
                "ln_certified({x}): got={got}, std={exp}, err={err}"
            );
        }
    }

    #[test]
    fn logarithms_of_powers_of_the_base_are_their_exponents() {
        for k in -1074..=1023 {
            let power = if k < -1022 {
                f64::from_bits(1 << (k + 1074))
            } else {
                pow2_normal(k)
            };
            assert_eq!(log2_certified(power), f64::from(k));
        }
        let mut power = 1.0;
        for n in 0..=22 {
            assert_eq!(log10_certified(power), f64::from(n));
            power *= 10.0;
        }
        for log in [log2_certified, log10_certified] {
            assert_eq!(log(1.0).to_bits(), 0);
            for zero in [0.0, -0.0] {
                assert_eq!(log(zero), f64::NEG_INFINITY);
            }
            assert_eq!(log(f64::INFINITY), f64::INFINITY);
            for x in [-5e-324, -1.0, f64::NEG_INFINITY, f64::NAN] {
                assert!(log(x).is_nan(), "x = {x}");
            }
        }
    }

    /// `k log_b(2)` is exact for every binary64 exponent `k`, and the parts of each constant
    /// fit together.
    #[test]
    fn constants_of_the_other_bases_fit_together() {
        let significand = LOG10_2_42_HI * pow2_normal(42);
        assert!(significand.fract() == 0.0 && significand < pow2_normal(42));
        for (inv, log2) in [
            ((INV_LN2_HI, INV_LN2_LO), (1.0, 0.0)),
            ((INV_LN10_HI, INV_LN10_LO), (LOG10_2_42_HI, LOG10_2_42_LO)),
        ] {
            // log_b(2) = ln(2) / ln(b)
            let (p, p_lo) = mul_hi_lo(LN2_HI, LN2_LO, inv.0, inv.1);
            let (s, s_lo) = two_sum(p, -log2.0);
            assert!((s + (s_lo + p_lo) - log2.1).abs() <= 1e-28);
        }
    }

    #[test]
    fn ln1p_certified_tiny_t() {
        for t in [1.0e-15, -1.0e-15, 1.0e-8, -1.0e-8, 0.25, -0.5, 100.0] {
            let got = ln1p_certified(t);
            let exp = t.ln_1p();
            let err = (got - exp).abs();
            assert!(err <= 4.0 * f64::EPSILON * exp.abs().max(1.0e-300));
        }
    }

    #[test]
    fn half_minus_atan_over_pi_survives_1e15() {
        let t = 1.0e15_f64;
        let got = half_minus_atan_over_pi(t);
        let exact = core::f64::consts::FRAC_1_PI / t;
        let rel = abs_f64(got - exact) / exact;
        assert!(rel < 1.0e-14, "rel={rel}");
    }

    fn ulp_distance(a: f64, b: f64) -> u64 {
        if a.to_bits() == b.to_bits() {
            return 0;
        }
        assert_eq!(a.is_sign_negative(), b.is_sign_negative());
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn exp_subnormal_midpoints_match_512_bit_references() {
        // MPFR and decimal arithmetic agree on both integer multiples of 2^-1074.
        for (bits, expected) in [
            (0xc086_3970_4ebc_b606, 0x0000_fd3e_0c0c_f493),
            (0xc086_31f8_85e2_f19e, 0x0002_8416_905e_ef76),
        ] {
            let x = f64::from_bits(bits);
            assert_eq!(exp_certified(x).to_bits(), expected);
            let mut batch = [x; 19];
            exp_certified_slice_inplace(&mut batch);
            assert!(batch.iter().all(|y| y.to_bits() == expected));
        }
    }

    #[test]
    fn exp_expm1_atan_and_acat_match_210bit_mpmath_oracles() {
        assert!(exp_certified(f64::NAN).is_nan());
        assert_eq!(exp_certified(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_certified(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_certified(0.0), 1.0);
        assert_eq!(exp_certified(-0.0), 1.0);
        assert_eq!(exp_certified(710.0), f64::INFINITY);
        assert_eq!(exp_certified(-746.0), 0.0);

        let exp_cases: [(f64, u64); 4] = [
            (-708.831_307_391_924_3, 0x000a_5b7d_a1a1_cd29),
            (-745.0, 0x0000_0000_0000_0001),
            (38.110_918_638_186_38, 0x435f_9cdb_4c71_5bf5),
            (f64::from_bits(0x4086_2e42_fefa_39ef), 0x7fef_ffff_ffff_ff2a),
        ];
        for (x, oracle_bits) in exp_cases {
            let got = exp_certified(x);
            let oracle = f64::from_bits(oracle_bits);
            assert!(
                ulp_distance(got, oracle) <= 1,
                "exp_certified({x}): got={:#018x}, oracle={oracle_bits:#018x}",
                got.to_bits()
            );
        }

        assert!(expm1_certified(f64::NAN).is_nan());
        assert_eq!(expm1_certified(f64::INFINITY), f64::INFINITY);
        assert_eq!(expm1_certified(f64::NEG_INFINITY), -1.0);
        assert_eq!(expm1_certified(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(expm1_certified(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(expm1_certified(-100.0), -1.0);
        assert_eq!(expm1_certified(1.0e-300), 1.0e-300);

        let expm1_cases: [(f64, u64); 2] = [
            (-0.015_903_045_635_701_663, 0xbf90_27e9_fcd3_ba13),
            (f64::from_bits(0xc042_b708_8723_20e2), 0xbff0_0000_0000_0000),
        ];
        for (x, oracle_bits) in expm1_cases {
            let got = expm1_certified(x);
            let oracle = f64::from_bits(oracle_bits);
            assert!(ulp_distance(got, oracle) <= 1);
        }

        assert!(atan_certified(f64::NAN).is_nan());
        assert_eq!(atan_certified(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(atan_certified(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(atan_certified(f64::INFINITY), PI_2_HI);
        assert_eq!(atan_certified(f64::NEG_INFINITY), -PI_2_HI);
        assert_eq!(atan_certified(1.0), core::f64::consts::FRAC_PI_4);
        assert_eq!(atan_certified(-1.0), -core::f64::consts::FRAC_PI_4);
        assert!(
            ulp_distance(
                atan_certified(0.307_064_526_579_852_6),
                f64::from_bits(0x3fd3_1135_762e_52b7)
            ) <= 1
        );

        assert_eq!(half_minus_atan_over_pi(0.0), 0.5);
        assert_eq!(half_minus_atan_over_pi(1.0), 0.25);
        assert_eq!(half_minus_atan_over_pi(-1.0), 0.75);
        assert_eq!(half_minus_atan_over_pi(f64::INFINITY), 0.0);
        assert_eq!(half_minus_atan_over_pi(f64::NEG_INFINITY), 1.0);
        assert!(
            ulp_distance(
                half_minus_atan_over_pi(1.0e15),
                f64::from_bits(0x3cb6_efc7_f00b_d25a)
            ) <= 1
        );
        assert!(
            ulp_distance(
                half_minus_atan_over_pi(3.907_367_265_142_753_4e300),
                f64::from_bits(0x016b_eebf_9af4_e93b)
            ) <= 1
        );
    }

    #[test]
    fn exp_subnormal_uses_the_tail_at_each_midpoint_spacing() {
        let one = 1_u64 << 52;
        let delta = f64::EPSILON / 16.0;
        for shift in 1..=53 {
            let m = -1022 - shift;
            let low = one >> shift;
            let middle = (low << shift) + (1_u64 << (shift - 1));
            let hi = middle as f64 * f64::EPSILON;
            for (lo, units) in [(-delta, low), (0.0, low + (low & 1)), (delta, low + 1)] {
                assert_eq!(exp_subnormal(hi, lo, m).to_bits(), units);
                assert_eq!(exp_subnormal(hi, lo, m), scale_pow2_exact_or_ro(hi, lo, m));
            }
        }
        let top = 2.0 - f64::EPSILON;
        assert_eq!(exp_subnormal(top, -delta, -1023).to_bits(), one - 1);
        assert_eq!(exp_subnormal(top, 0.0, -1023), f64::MIN_POSITIVE);
        assert_eq!(exp_subnormal(top, delta, -1023), f64::MIN_POSITIVE);
    }

    #[test]
    fn exp_certified_slice_matches_scalar_all_lengths() {
        let base = [
            -746.0,
            -708.5,
            -10.25,
            -1.0,
            -1.0e-12,
            0.0,
            1.0e-12,
            0.5,
            1.0,
            core::f64::consts::PI,
            38.11,
            708.0,
            709.5,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for len in 0..=base.len() {
            let mut out = alloc::vec![0.0_f64; len];
            exp_certified_slice(&base[..len], &mut out);
            for (i, (&x, &y)) in base[..len].iter().zip(out.iter()).enumerate() {
                let ref_y = exp_certified(x);
                if ref_y.is_nan() {
                    assert!(y.is_nan(), "expected NaN at len={len} i={i}");
                } else if ref_y.is_infinite() {
                    assert_eq!(y, ref_y, "inf mismatch at len={len} i={i}");
                } else {
                    assert_eq!(
                        y.to_bits(),
                        ref_y.to_bits(),
                        "exp_certified_slice bit mismatch at len={len} i={i} x={x}: {y} ({:#018x}) vs {ref_y} ({:#018x})",
                        y.to_bits(),
                        ref_y.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn exp_certified_slice_inplace_matches_scalar() {
        let base = [
            -746.0,
            -708.5,
            -10.25,
            -1.0,
            -1.0e-12,
            0.0,
            1.0e-12,
            0.5,
            1.0,
            core::f64::consts::PI,
            38.11,
            708.0,
            709.5,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for len in 0..=base.len() {
            let mut buf = base[..len].to_vec();
            exp_certified_slice_inplace(&mut buf);
            for (i, &x) in base[..len].iter().enumerate() {
                let ref_y = exp_certified(x);
                let y = buf[i];
                if ref_y.is_nan() {
                    assert!(y.is_nan(), "expected NaN at len={len} i={i}");
                } else {
                    assert_eq!(y.to_bits(), ref_y.to_bits(), "len={len} i={i}");
                }
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn exp_certified_cross_isa_bit_exact() {
        let mut xs = alloc::vec![
            -746.0,
            -708.5,
            -706.0,
            -10.25,
            -1.0,
            -1.110_223_024_625_156_5e-16,
            -5.551_115_123_125_783e-17,
            -f64::from_bits(0x3c9f_ffff_ffff_ffff),
            -0.0,
            0.0,
            f64::from_bits(1),
            5.551_115_123_125_783e-17,
            f64::from_bits(0x3c9f_ffff_ffff_ffff),
            1.110_223_024_625_156_5e-16,
            0.5,
            1.0,
            core::f64::consts::PI,
            38.11,
            708.0,
            709.0,
            709.5,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for i in 0..257 {
            xs.push(-705.5 + (i as f64) * (1414.0 / 257.0));
        }
        crate::lanes::assert_isas_match_scalar::<Exp, 1>(&xs);
    }

    #[test]
    fn ln_lanes_cover_positive_finites() {
        let limits = [0.0, f64::MIN_POSITIVE, f64::MAX];
        check_limits::<Ln, 1>(&limits, |x| x.is_finite() && x > 0.0);
    }

    #[test]
    fn ln_finite_positive_matches_scalar_bits() {
        let mut xs = alloc::vec![
            f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE / 2.0,
            0.5,
            0.6875,
            0.999_999_999_999_999_8,
            1.0,
            1.000_000_000_000_000_2,
            1.375,
            core::f64::consts::E,
            2.0,
            10.0,
            1.0e-300,
            1.0e300,
            f64::MAX,
        ];
        for exp in -1022i32..=1023 {
            xs.push(f64::from_bits(((exp + 1023) as u64) << 52));
        }
        for x in xs {
            let got = Ln::eval(x)[0];
            let want = ln_certified(x);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "ln lane at {x:e}: {got:e} ({:#018x}) vs {want:e} ({:#018x})",
                got.to_bits(),
                want.to_bits()
            );
        }
    }

    #[test]
    fn ln_certified_slice_matches_scalar_all_lengths() {
        let base = [
            f64::from_bits(1),
            1.0e-320,
            f64::MIN_POSITIVE,
            0.5,
            0.6875,
            1.0,
            1.375,
            core::f64::consts::E,
            10.0,
            1.0e300,
            f64::MAX,
            0.0,
            -0.0,
            -1.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
        ];
        for len in 0..=base.len() {
            let mut out = alloc::vec![0.0_f64; len];
            ln_certified_slice(&base[..len], &mut out);
            for (i, (&x, &y)) in base[..len].iter().zip(out.iter()).enumerate() {
                let ref_y = ln_certified(x);
                assert_eq!(
                    y.to_bits(),
                    ref_y.to_bits(),
                    "ln_certified_slice bit mismatch at len={len} i={i} x={x:e}"
                );
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn ln_certified_cross_isa_bit_exact() {
        let mut xs = alloc::vec![
            f64::from_bits(1),
            f64::from_bits(0x000f_ffff_ffff_ffff),
            f64::MIN_POSITIVE,
            1.0e-300,
            0.5,
            0.6875,
            1.0,
            1.375,
            core::f64::consts::E,
            2.0,
            1.0e300,
            f64::MAX,
            0.0,
            -0.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for i in 0..400i32 {
            let exp = -1074 + i * 5;
            let frac = ((i as u64) * 0x9e37) & 0x000f_ffff_ffff_ffff;
            let bits = if exp < -1022 {
                let shift = (-1022 - exp) as u32;
                (frac | 1) >> shift.min(52)
            } else {
                (((exp + 1023) as u64) << 52) | frac
            };
            xs.push(f64::from_bits(bits.max(1)));
        }
        crate::lanes::assert_isas_match_scalar::<Ln, 1>(&xs);
    }

    #[test]
    fn ln_slice_repairs_one_special_lane() {
        let specials = [
            0.0,
            -0.0,
            -1.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
        ];
        let offsets = [0usize, 1, 3, 7, 8, 15, 16, 31, 32, 63, 100];
        for special in specials {
            for at in offsets {
                let mut xs = alloc::vec![1.0_f64; 128];
                for (i, x) in xs.iter_mut().enumerate() {
                    *x = 0.5 + (i % 9) as f64 * 0.125;
                }
                xs[at] = special;
                let mut certified = alloc::vec![0.0_f64; xs.len()];
                let mut fast = alloc::vec![0.0_f64; xs.len()];
                ln_certified_slice(&xs, &mut certified);
                ln_fast_slice(&xs, &mut fast);
                for (i, &x) in xs.iter().enumerate() {
                    let want = ln_certified(x);
                    let got = certified[i];
                    if want.is_nan() {
                        assert!(got.is_nan(), "certified i={i}");
                    } else {
                        assert_eq!(got.to_bits(), want.to_bits(), "certified i={i} x={x:e}");
                    }
                    let want_fast = ln_fast(x);
                    let got_fast = fast[i];
                    if want_fast.is_nan() {
                        assert!(got_fast.is_nan(), "fast i={i}");
                    } else {
                        assert_eq!(
                            got_fast.to_bits(),
                            want_fast.to_bits(),
                            "fast i={i} x={x:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ln_fast_slice_matches_its_scalar() {
        let mut base = alloc::vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            0.5,
            0.6875,
            1.375,
            2.0,
            10.0,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for exp in -1074i32..=1023 {
            let bits = if exp < -1022 {
                1u64 << (exp + 1074)
            } else {
                ((exp + 1023) as u64) << 52
            };
            base.push(f64::from_bits(bits.max(1)));
            base.push(f64::from_bits(bits | 0x0005_5555_5555_5555));
        }
        for len in [0usize, 1, 3, 4, 7, 8, 15, 16, 31, base.len()] {
            let mut out = alloc::vec![0.0_f64; len];
            ln_fast_slice(&base[..len], &mut out);
            for (i, (&x, &y)) in base[..len].iter().zip(out.iter()).enumerate() {
                let ref_y = ln_fast(x);
                if ref_y.is_nan() {
                    assert!(y.is_nan(), "expected NaN at len={len} i={i}");
                } else {
                    assert_eq!(y.to_bits(), ref_y.to_bits(), "len={len} i={i} x={x:e}");
                }
            }
        }
    }

    #[test]
    fn ln_fast_stays_near_the_certified_logarithm() {
        let mut max_certified = 0u64;
        let mut at_certified = 1.0_f64;
        #[cfg(feature = "std")]
        let mut max_libm = 0u64;
        #[cfg(feature = "std")]
        let mut at_libm = 1.0_f64;
        let mut differed = false;
        let mut check = |x: f64| {
            let fast = ln_fast(x);
            let certified = ln_certified(x);
            let d_c = ulp_distance(fast, certified);
            if d_c > max_certified {
                max_certified = d_c;
                at_certified = x;
            }
            #[cfg(feature = "std")]
            {
                let libm = x.ln();
                let d_l = ulp_distance(fast, libm);
                if d_l > max_libm {
                    max_libm = d_l;
                    at_libm = x;
                }
            }
            differed |= fast.to_bits() != certified.to_bits();
        };
        for exp in -1022i32..=1023 {
            let bits = ((exp + 1023) as u64) << 52;
            check(f64::from_bits(bits | 0x000f_ffff_ffff_f800));
            check(0.6875 * f64::from_bits(bits));
            check(1.3749999999999998 * f64::from_bits(bits));
        }
        let mut x = f64::from_bits(1);
        while x.is_finite() && x > 0.0 {
            check(x);
            x = f64::from_bits(x.to_bits() + (1 << 42));
        }
        assert!(differed, "ln_fast matched ln_certified on the whole grid");
        assert!(
            max_certified <= 1,
            "ln_fast is {max_certified} ULP from ln_certified at {at_certified:e}"
        );
        #[cfg(feature = "std")]
        assert!(
            max_libm <= 1,
            "ln_fast is {max_libm} ULP from libm at {at_libm:e}"
        );
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn ln_fast_cross_isa_bit_exact() {
        let mut xs = alloc::vec![
            f64::from_bits(1),
            1.0e-320,
            f64::MIN_POSITIVE,
            0.5,
            0.6875,
            1.0,
            1.375,
            10.0,
            f64::MAX,
            0.0,
            -0.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for exp in (-1022i32..=1023).step_by(17) {
            let bits = ((exp + 1023) as u64) << 52;
            xs.push(f64::from_bits(bits | 0x000a_5a5a_5a5a_5a5a));
        }
        crate::lanes::assert_isas_match_scalar::<LnFast, 1>(&xs);
    }

    #[test]
    fn one_minus_sum_preserves_sub_ulp_tail_for_len_ge_16() {
        // 16 exact dyadic probabilities summing to 1 - 2^-56; rounding sum(probs)
        // to binary64 first would round to 1.0 and return 0.0.
        let tiny = f64::from_bits((1023u64 - 56) << 52); // 2^-56 exact
        let mut probs = [0.0625_f64; 16];
        probs[15] = 0.0625 - tiny; // exact in binary64 since ulp(1/16) = 2^-56
        let got = one_minus_sum(&probs);
        assert_eq!(got, tiny, "expected 2^-56 ({tiny:e}), got {got:e}");

        // Also check non-multiple-of-4 length >= 16 with huge cancelling terms.
        let mut cancel = [0.0_f64; 19];
        cancel[0] = 1.0e16;
        cancel[1] = 0.5;
        cancel[2] = -1.0e16;
        let eps = f64::from_bits((1023u64 - 50) << 52);
        cancel[18] = 0.5 - eps;
        assert_eq!(one_minus_sum(&cancel), eps);
    }
}

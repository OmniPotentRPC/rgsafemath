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
//!   <https://doi.org/10.1145/63522.214389>) and a degree-6 Sollya polynomial,
//!   with a Boldo--Melquiond round-to-odd step for subnormal results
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
use crate::lanes::packed::{Eight, Job, dispatch, fused};
use crate::lanes::{
    Kernel, Lanes, PART, Table32, Table128, fast_two_sum, map_slice, map_slice_inplace,
    map_slice_parallel, quotient, two_sum,
};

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

/// IEEE-754 round-to-nearest-even for `|z| < 2^51` without `std`.
#[inline(always)]
pub(crate) fn round_to_i64(z: f64) -> i64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    ((z + MAGIC) - MAGIC) as i64
}

/// Exact binary64 power of two `2^m` for `-1022 <= m <= 1023`.
#[inline(always)]
pub(crate) fn pow2_normal(m: i32) -> f64 {
    f64::from_bits(((m + 1023) as u64) << 52)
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

/// [`LN_TABLE`] in the layout that [`Lanes::lookup128`] reads.
static LN_LANES: Table128 = {
    let mut rows = [[0.0; 4]; 128];
    let mut j = 0;
    while j < 128 {
        let (inv, hi, lo) = LN_TABLE[j];
        rows[j] = [inv, f64::from_bits(hi), f64::from_bits(lo), 0.0];
        j += 1;
    }
    Table128(rows)
};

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

/// [`ln_split`] in every lane, for the numbers from `f64::MIN_POSITIVE` to `f64::MAX`.
#[inline(always)]
fn ln_split_lanes<L: Lanes>(x: L) -> (L, L, L, L) {
    // x = 2^k z with z in [0.6875, 1.375). Adding 0.625 to the mantissa carries into the exponent
    // for a mantissa from 1.375 on, so that the exponent becomes that of 2^k.
    let w = x.add_bits(0x000a_0000_0000_0000);
    let z = w
        .and_mask(0x000f_ffff_ffff_ffff)
        .add_bits(0x3fe6_0000_0000_0000);
    // An integer below 2^52 in the mantissa of 2^52 adds itself.
    const TWO52: f64 = 4_503_599_627_370_496.0;
    let biased = w.shr_bits::<52>().add_bits(TWO52.to_bits());
    let k = biased - L::splat(TWO52 + 1023.0);
    let (inv, l, l_lo) = L::lookup128(w.shr_bits::<45>(), &LN_LANES);
    // No rounding error, as in [`ln_argument`].
    (k, l, l_lo, z.fma(inv, L::splat(-1.0)))
}

/// [`ln_reduce`] in every lane, for the numbers of [`ln_split_lanes`].
#[inline(always)]
fn ln_reduce_lanes<L: Lanes>(x: L) -> (L, L, L) {
    let (k, l, l_lo, r) = ln_split_lanes(x);
    // The first of the two has no rounding error.
    let t = k.fma(L::splat(LN2_42_HI), l);
    (t, k * L::splat(LN2_42_LO) + l_lo, r)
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

/// `2^-7`. Below it, [`ln1p_dd`] needs no table.
const LN1P_SMALL: f64 = 0.007_812_5;

/// `ln(1 + t + t_lo)` as an unevaluated sum, for finite `t + t_lo > -1` with
/// `|t_lo| <= 2^-44 |t|`.
#[inline(always)]
pub(crate) fn ln1p_dd(t: f64, t_lo: f64) -> (f64, f64) {
    if abs_f64(t) < LN1P_SMALL {
        let (hi, lo) = ln_tail(0.0, 0.0, t);
        return (hi, lo + (t_lo - t_lo * t));
    }
    let (s, s_lo) = two_sum(1.0, t);
    let (hi, lo) = ln_dd(s);
    (hi, lo + (s_lo + t_lo) / s)
}

/// The factor of [`round_checked`] for a relative distance.
pub(crate) const fn margin(distance: f64) -> f64 {
    // 2^54
    1.0 / (1.0 - 18_014_398_509_481_984.0 * distance)
}

/// `hi + lo` rounded, and the sign bit set in the lanes where every number within the relative
/// distance of `margin` around that sum rounds to the same. Requires `|hi| >= |lo|`.
///
/// `rest` has no rounding error. If `margin * rest` does not reach past the middle between
/// `y` and its neighbour at the distance `d`, then `rest` stays away from that middle by at
/// least `2^54 distance d / 2`. That is `distance * |y|` or more, because `|y| <= 2^53 d`.
#[inline(always)]
fn round_checked<L: Lanes>(hi: L, lo: L, margin: f64) -> (L, L) {
    let y = hi + lo;
    let rest = lo - (y - hi);
    let moved = y + rest * L::splat(margin);
    (y, (moved - y).abs_within(0.0))
}

/// Bound on the relative error of [`ln_dd`], and of the same steps in the lanes.
///
/// The terms from `r^3` on have eight rounding errors, `2^-53 |r|^3 / 3` each. They matter
/// most for `x` next to `1 +- 2^-7`, where the result is `r`.
pub(crate) const LN_ERROR: f64 = 1.9e-20;

/// Body of [`ln_certified`].
#[inline(always)]
pub(crate) fn ln_correct(x: f64) -> f64 {
    if !(x > 0.0 && x < f64::INFINITY) {
        return ln_inline(x);
    }
    let (hi, lo) = ln_dd(x);
    let (y, right) = round_checked(hi, lo, const { margin(LN_ERROR) });
    if right.all_negative() {
        y
    } else {
        accurate::ln(x)
    }
}

/// `ln(x)` with one rounding of [`ln_dd`], inlined into the kernels that call it.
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
    /// Natural logarithm over the full binary64 domain, subnormal inputs included, rounded
    /// correctly.
    ///
    /// `x = 2^k z` with `z` in `[0.6875, 1.375)`. A 128-entry table reduces `z` exactly
    /// to `|r| <= 2^-7`, and the result is summed in double-double and rounded once.
    /// No step needs an FMA. One argument in 2900 is too close to the middle between two
    /// numbers. Its logarithm comes from 128-bit integers.
    pub fn ln_certified(x: f64) -> f64 => crate::quick::ln, else ln_correct;
}

pub(crate) struct Ln;

impl Kernel<1> for Ln {
    const NS: f64 = 1.5;
    #[inline(always)]
    fn quick<L: Lanes>(x: L) -> ([L; 1], L) {
        let (t, t_lo, r) = ln_reduce_lanes(x);
        let (hi, lo) = ln_tail(t, t_lo, r);
        let (y, right) = round_checked(hi, lo, const { margin(LN_ERROR) });
        ([y], right.and(x.within(f64::MIN_POSITIVE, f64::MAX)))
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [ln_certified(x)]
    }
}

/// `out[i] = ln_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A subnormal number, a zero, a
/// negative number, an infinity and a NaN are evaluated on their own, and so is a number whose
/// logarithm is too close to the middle between two numbers.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn ln_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Ln, 1>(xs, [out]);
}

/// `t + t_lo + ln(1 + r)` with a shorter tail than [`ln_tail`], rounded.
///
/// [`fast_two_sum`] keeps the cancellation between the table value and `r`.
/// The tail is an eighth-degree Horner form, and each product is an FMA.
#[inline(always)]
fn ln_fast_tail<L: Lanes>((t, t_lo, r): (L, L, L)) -> L {
    let (s, s_lo) = fast_two_sum(t, r);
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
    ln_fast_tail(ln_reduce(x))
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
    const NS: f64 = 1.0;
    #[inline(always)]
    fn quick<L: Lanes>(x: L) -> ([L; 1], L) {
        let y = ln_fast_tail(ln_reduce_lanes(x));
        ([y], x.within(f64::MIN_POSITIVE, f64::MAX))
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [ln_fast(x)]
    }
}

/// `out[i] = ln_fast(xs[i])`, with the same bits.
///
/// Runs like [`ln_certified_slice`], which remains the default.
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

struct Ln1p;

impl Kernel<1> for Ln1p {
    const NS: f64 = 2.0;
    /// [`ln1p_dd`] in every lane, rounded once.
    #[inline(always)]
    fn quick<L: Lanes>(x: L) -> ([L; 1], L) {
        const BELOW: f64 = f64::from_bits(LN1P_SMALL.to_bits() - 1);
        let zero = L::splat(0.0);
        let (s, s_lo) = two_sum(L::splat(1.0), x);
        let (t, t_lo, r) = ln_reduce_lanes(s);
        let ax = x.abs();
        let t = ax.choose(BELOW, zero, t);
        let t_lo = ax.choose(BELOW, zero, t_lo);
        let r = ax.choose(BELOW, x, r);
        let (hi, lo) = ln_tail(t, t_lo, r);
        let y = hi + (lo + ax.choose(BELOW, zero, s_lo / s));
        // The result for -0.0 is -0.0. The finite numbers above -1 have a finite s > 0.
        let done = s.within(f64::MIN_POSITIVE, f64::MAX);
        ([y.with_sign_of(x)], done)
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [ln1p_certified(x)]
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

/// The logarithm of a finite `x > 0` to the base `b` as an unevaluated sum, given `1 / ln(b)`
/// and `log_b(2)` as unevaluated sums. The high part of `log_b(2)` times a binary64 exponent
/// has to be exact.
///
/// The exponent does not pass through the natural logarithm. It dominates the result outside
/// of `[0.6875, 1.375)`, where it is not 0.
#[inline(always)]
pub(crate) fn log_base_dd(x: f64, inv_ln_b: (f64, f64), log_b_2: (f64, f64)) -> (f64, f64) {
    let (k, l, l_lo, r) = ln_split(x);
    let (l, l_lo) = ln_tail(l, l_lo, r);
    let (p, p_lo) = mul_hi_lo(l, l_lo, inv_ln_b.0, inv_ln_b.1);
    let (s, s_lo) = two_sum(k * log_b_2.0, p);
    (s, s_lo + (p_lo + k * log_b_2.1))
}

/// Bound on the relative error of [`log_base_dd`]. The product with `1 / ln(b)` adds three
/// rounding errors to those of [`ln_dd`], and leaves out the product of the low parts.
pub(crate) const LOG_BASE_ERROR: f64 = 3e-20;

/// [`log_base_dd`] rounded correctly, with the values of a logarithm at the other `x`.
#[inline(always)]
fn log_base(
    x: f64,
    inv_ln_b: (f64, f64),
    log_b_2: (f64, f64),
    accurate: impl Fn(f64) -> f64,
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
    if right.all_negative() { y } else { accurate(x) }
}

/// Body of [`log2_certified`].
#[inline(always)]
pub(crate) fn log2_inline(x: f64) -> f64 {
    log_base(x, (INV_LN2_HI, INV_LN2_LO), (1.0, 0.0), accurate::log2)
}

fma_dispatch! {
    /// Logarithm to the base 2 over the full binary64 domain, subnormal inputs included,
    /// rounded correctly. The result for a power of two is its exponent.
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
    /// rounded correctly. The result for a power of ten that is a binary64 number, `1` to
    /// `1e22`, is its exponent.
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
const LN2_32_HI: f64 = f64::from_bits(0x3f96_2e42_ff00_0000);
/// Second Cody--Waite chunk of `ln(2)/32` (~86 bits combined).
const LN2_32_LO: f64 = f64::from_bits(0xbd77_1843_2a1b_0e26);
/// Third Cody--Waite chunk of `ln(2)/32` (~139 bits combined).
const LN2_32_LO2: f64 = f64::from_bits(0xba09_ff03_4254_2fc3);

/// Largest finite binary64 `x` whose `exp(x)` does not overflow (`ln(f64::MAX)`).
const EXP_OVF_THRESHOLD: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
/// Smallest binary64 `x` whose `exp(x)` may round to a non-zero subnormal (`ln(2^-1075)`).
const EXP_UDF_THRESHOLD: f64 = f64::from_bits(0xc087_4910_d52d_3052);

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
const EXPM1_POLY7: [u64; 5] = [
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

/// [`EXP2_TABLE_HI_LO`] in the layouts that the lanes read.
static EXP2: Table32 = Table32::new(&EXP2_TABLE_HI_LO);

/// `exp(x) = (hi + lo) * 2^m` for `|x| <= 750`. Returns `(hi, lo, t)` with `m` in bits 5
/// and up of `t`.
///
/// Writes `x = (32 m + j) ln(2)/32 + r + dr` with integers `m` and `0 <= j < 32`, so that
/// `exp(x) = 2^m 2^(j/32) exp(r + dr)`.
#[inline(always)]
pub(crate) fn exp_unscaled<L: Lanes>(x: L) -> (L, L, L) {
    let shift = L::splat(6_755_399_441_055_744.0); // 1.5 * 2^52
    let t = x * L::splat(INV_LN2_32) + shift;
    let kf = t - shift;
    let r_hi = (-kf).fma(L::splat(LN2_32_HI), x);
    let (p_lo, p_lo_err) = kf.two_prod(L::splat(LN2_32_LO));
    let (r, dr1) = two_sum(r_hi, -p_lo);
    let dr = dr1 - kf.fma(L::splat(LN2_32_LO2), p_lo_err);

    let q = L::splat_bits(EXP_POLY6[4])
        .fma(r, L::splat_bits(EXP_POLY6[3]))
        .fma(r, L::splat_bits(EXP_POLY6[2]))
        .fma(r, L::splat_bits(EXP_POLY6[1]))
        .fma(r, L::splat_bits(EXP_POLY6[0]));
    let poly_hi = (r * r).fma(q, dr);

    let (th, tl) = L::lookup32(t, &EXP2);
    let (pr_hi, pr_lo) = th.two_prod(r);
    let (s_hi, s_lo) = fast_two_sum(th, pr_hi);
    let delta = (s_lo + pr_lo) + (tl + th.fma(poly_hi, tl * r));
    (s_hi, delta, t)
}

pub(crate) struct Exp;

impl Kernel<1> for Exp {
    const NS: f64 = 0.7;
    #[inline(always)]
    fn quick<L: Lanes>(x: L) -> ([L; 1], L) {
        let above = x.zero_where_below(x, EXP_UDF_THRESHOLD);
        let (hi, lo, t) = exp_unscaled(above);
        let (y, right) = round_checked(hi, lo, const { margin(EXP_ERROR) });
        let y = y.scale_by_bits5(t).zero_where_below(x, EXP_UDF_THRESHOLD);
        ([y], right.and(above.abs_within(706.0)))
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [exp_certified(x)]
    }
}

/// Bound on the relative error of [`exp_unscaled`].
///
/// The polynomial takes [`EXP_POLY_REL_BOUND`]. The square term is at most `2^-14` of the
/// result and has six rounding errors, `3.4e-20` in total. The products `dr * r` and
/// `tl * r^2 / 2`, which are left out, are below `1e-20` each.
pub(crate) const EXP_ERROR: f64 = 1.9e-19;

/// Body of [`exp_certified`].
#[inline(always)]
pub(crate) fn exp_correct(x: f64) -> f64 {
    if (-706.0..=709.0).contains(&x) {
        let (hi, lo, t) = exp_unscaled(x);
        let (y, right) = round_checked(hi, lo, const { margin(EXP_ERROR) });
        if right.all_negative() {
            return y.scale_by_bits5(t);
        }
    } else if !(EXP_UDF_THRESHOLD..=EXP_OVF_THRESHOLD).contains(&x) {
        return exp_inline(x);
    }
    accurate::exp(x)
}

/// `exp(x)` with one rounding of [`exp_unscaled`], inlined into the kernels that call it.
#[inline(always)]
pub(crate) fn exp_inline(x: f64) -> f64 {
    let normal = (-706.0..=709.0).contains(&x);
    if !normal {
        if x.is_nan() {
            return x;
        }
        if x > EXP_OVF_THRESHOLD {
            return f64::INFINITY;
        }
        if x < EXP_UDF_THRESHOLD {
            return 0.0;
        }
    }
    let (hi, lo, t) = exp_unscaled(x);
    if normal {
        (hi + lo).scale_by_bits5(t)
    } else {
        let m = round_to_i64(x * INV_LN2_32) >> 5;
        scale_pow2_exact_or_ro(hi, lo, m as i32)
    }
}

fma_dispatch! {
    /// Exponential `exp(x)` over the full binary64 domain, subnormal results included, rounded
    /// correctly, with no `libm` dependency.
    ///
    /// One argument in 290 is too close to the middle between two numbers for the
    /// double-double sum. Its result comes from 128-bit integers, and so does a subnormal one.
    pub fn exp_certified(x: f64) -> f64 => crate::quick::exp, else exp_correct;
}

/// `out[i] = exp_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A NaN, an argument above `706`,
/// and one with a nonzero result below `exp(-706)` are evaluated on their own.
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
pub(crate) fn exp_dd_unscaled_lanes<L: Lanes>(x: L) -> (L, L, L) {
    let shift = L::splat(6_755_399_441_055_744.0);
    let t = x * L::splat(INV_LN2_32) + shift;
    let kf = t - shift;
    // The product has no rounding error.
    let r_hi = (-kf).fma(L::splat(LN2_32_HI), x);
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

    let c3 = f64::from_bits(EXPM1_POLY7[0]);
    let c4 = f64::from_bits(EXPM1_POLY7[1]);
    let c5 = f64::from_bits(EXPM1_POLY7[2]);
    let c6 = f64::from_bits(EXPM1_POLY7[3]);
    let c7 = f64::from_bits(EXPM1_POLY7[4]);

    let mut q = fma_f64(c7, r, c6);
    q = fma_f64(q, r, c5);
    q = fma_f64(q, r, c4);
    q = fma_f64(q, r, c3);
    let (h, h_lo) = two_prod_fma(0.5 * r, r);
    let (p, p_err) = fast_two_sum(r, h);
    let p_lo = p_err + ((h_lo + (r * r) * (r * q)) + (dr + dr * r));
    (k, (p, p_lo))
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
fn exp_product((t, t_lo): (f64, f64), (p, p_lo): (f64, f64)) -> (f64, f64) {
    let (m, m_err) = two_prod_fma(t, p);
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

/// `exp(x) = (hi + lo) * 2^m` for `|x| <= 2048`, with a relative error of about `2^-73`.
/// That of [`exp_dd_unscaled`] is `2^-62`.
#[inline(always)]
pub(crate) fn exp_fine_unscaled(x: f64) -> ((f64, f64), i32) {
    let (k, p) = exp_reduce(x);
    let [th, tl] = EXP2.pairs[(k & 31) as usize];
    (exp_product((th, tl), p), (k >> 5) as i32)
}

/// `exp(x)` as an unevaluated sum in every lane, for `|x| <= 700`.
///
/// The relative error is below `2^-64`. That of [`exp_fine_dd`] is smaller, at a higher cost.
/// `exp(0)` is exactly `(1, 0)`.
#[inline(always)]
pub(crate) fn exp_pair_lanes<L: Lanes>(x: L) -> (L, L) {
    let shift = L::splat(6_755_399_441_055_744.0); // 1.5 * 2^52
    let t = x.fma(L::splat(INV_LN2_32), shift);
    let k = shift - t;
    // The first step is exact, and r + r_lo is off by less than 2^-76.
    let r_hi = k.fma(L::splat(LN2_32_HI), x);
    let r = k.fma(L::splat(LN2_32_LO), r_hi);
    let r_lo = k.fma(L::splat(LN2_32_LO), r_hi - r);

    // exp(r + r_lo) = 1 + r + w
    let q = L::splat_bits(EXPM1_POLY7[4])
        .fma(r, L::splat_bits(EXPM1_POLY7[3]))
        .fma(r, L::splat_bits(EXPM1_POLY7[2]))
        .fma(r, L::splat_bits(EXPM1_POLY7[1]))
        .fma(r, L::splat_bits(EXPM1_POLY7[0]))
        .fma(r, L::splat(0.5));
    let w = (r * r).fma(q, r_lo);

    // (T + T_lo) (1 + r + w), where T - s is exact.
    let (th, tl) = L::lookup32(t, &EXP2);
    let s = th.fma(r, th);
    let s_lo = th.fma(r, th - s);
    let (hi, lo) = fast_two_sum(s, (s_lo + tl) + th.fma(w, tl * r));
    let scale = L::splat(1.0).scale_by_bits5(t);
    (hi * scale, lo * scale)
}

/// `exp(x) - 1` as an unevaluated sum for `|x| <= 708`.
#[inline(always)]
pub(crate) fn expm1_dd(x: f64) -> (f64, f64) {
    let ((t, t_lo), (p, p_lo)) = exp_split(x);
    let (m, m_err) = two_prod_fma(t, p);
    let m_lo = m_err + (t * p_lo + t_lo * p);
    let (u, u_lo) = two_sum(t, -1.0);
    let (v, v_lo) = two_sum(u, m);
    fast_two_sum(v, v_lo + (u_lo + (m_lo + t_lo)))
}

/// Body of [`expm1_certified`].
#[inline(always)]
pub(crate) fn expm1_inline(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    if x > EXP_OVF_THRESHOLD {
        return f64::INFINITY;
    }
    if x < -39.0 {
        return -1.0;
    }
    // 2^-54
    if abs_f64(x) < 5.551_115_123_125_783e-17 {
        return x;
    }
    if x >= 45.0 {
        return exp_inline(x);
    }
    let (hi, lo) = expm1_dd(x);
    hi + lo
}

fma_dispatch! {
    /// Cancellation-free `exp(x) - 1` across the full binary64 domain, with no `libm`
    /// dependency. The largest error found is `0.502 ULP`.
    pub fn expm1_certified(x: f64) -> f64 => crate::quick::expm1, else expm1_inline;
}

/// `2^-54`. [`expm1_inline`] returns `x` below this magnitude.
const EXPM1_TINY: f64 = 5.551_115_123_125_783e-17;

/// [`exp_split`] on every lane.
///
/// The reduction is the same multiply and subtract as the scalar split.
/// The power of two is a real multiply of both table parts.
/// Bit scaling is valid only near binade 1, and the table low part is smaller.
#[inline(always)]
fn exp_split_lanes<L: Lanes>(x: L) -> ((L, L), (L, L)) {
    let shift = L::splat(6_755_399_441_055_744.0);
    let t = x * L::splat(INV_LN2_32) + shift;
    let kf = t - shift;
    // The product has no rounding error.
    let r_hi = (-kf).fma(L::splat(LN2_32_HI), x);
    let (q_lo, q_lo_err) = kf.two_prod(L::splat(LN2_32_LO));
    let (r, dr1) = two_sum(r_hi, -q_lo);
    let dr = dr1 - (q_lo_err + kf * L::splat(LN2_32_LO2));
    let c3 = L::splat_bits(EXPM1_POLY7[0]);
    let c4 = L::splat_bits(EXPM1_POLY7[1]);
    let c5 = L::splat_bits(EXPM1_POLY7[2]);
    let c6 = L::splat_bits(EXPM1_POLY7[3]);
    let c7 = L::splat_bits(EXPM1_POLY7[4]);
    let q = c7.fma(r, c6).fma(r, c5).fma(r, c4).fma(r, c3);
    let (h, h_lo) = (L::splat(0.5) * r).two_prod(r);
    let (p, p_err) = fast_two_sum(r, h);
    let p_lo = p_err + ((h_lo + (r * r) * (r * q)) + (dr + dr * r));
    let (th, tl) = L::lookup32(t, &EXP2);
    // Bit scaling is valid on a binade near 1. The table low part is far smaller,
    // so both parts take the power of two as a real multiply.
    let scale = L::splat(1.0).scale_by_bits5(t);
    ((th * scale, tl * scale), (p, p_lo))
}

/// [`expm1_dd`] on every lane, rounded once.
#[inline(always)]
fn expm1_lanes<L: Lanes>(x: L) -> L {
    let ((t, t_lo), (p, p_lo)) = exp_split_lanes(x);
    let (m, m_err) = t.two_prod(p);
    let m_lo = m_err + (t * p_lo + t_lo * p);
    let (u, u_lo) = two_sum(t, -L::splat(1.0));
    let (v, v_lo) = two_sum(u, m);
    let (hi, lo) = fast_two_sum(v, v_lo + (u_lo + (m_lo + t_lo)));
    hi + lo
}

struct Expm1;

impl Kernel<1> for Expm1 {
    const NS: f64 = 1.4;
    #[inline(always)]
    fn quick<L: Lanes>(x: L) -> ([L; 1], L) {
        const TINY: f64 = f64::from_bits(EXPM1_TINY.to_bits() - 1);
        const END: f64 = f64::from_bits(45.0_f64.to_bits() - 1);
        // expm1(-39) rounds to -1.
        let y = expm1_lanes(L::splat(-39.0).larger(x));
        ([x.abs().choose(TINY, x, y)], x.at_most(END))
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [expm1_certified(x)]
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
    let ax = abs_f64(x);
    if x.is_nan() || ax < 2.0e-10 {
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

/// The first 32 entries of [`ATAN_TABLE_HI_LO`].
static ATAN32: Table32 = Table32::new(&atan_table_head());

/// [`atan_unit_hi_lo`] in every lane for `0 <= u <= 1`, before its last normalization.
///
/// The sum of the two parts has the bits of [`atan_inline`], zeros and tiny numbers included.
#[inline(always)]
fn atan_unit_lanes<L: Lanes>(u: L) -> (L, L) {
    let one = L::splat(1.0);
    let shift = L::splat(6_755_399_441_055_744.0); // 1.5 * 2^52
    let t = u * L::splat(32.0) + shift;
    let a = (t - shift) * L::splat(1.0 / 32.0);

    // q + q_lo = (u - a) / (1 + u a), where u - a has no rounding error
    let num = u - a;
    let (p, p_lo) = u.two_prod(a);
    let (den, den_lo) = fast_two_sum(one, p);
    let den_lo = den_lo + p_lo;
    let y = one / den;
    let q = quotient(num, den, y);
    let q_lo = quotient((-q).fma(den, num) - q * den_lo, den, y);

    let w = q * q;
    let c = L::splat_bits(ATAN_POLY9[3])
        .fma(w, L::splat_bits(ATAN_POLY9[2]))
        .fma(w, L::splat_bits(ATAN_POLY9[1]))
        .fma(w, L::splat_bits(ATAN_POLY9[0]));

    // The table in the registers has no room for the entry of a = 1.
    const LAST: f64 = f64::from_bits(0.984_375_f64.to_bits() - 1);
    let (th, tl) = L::lookup32(t, &ATAN32);
    let th = u.choose(LAST, th, L::splat_bits(ATAN_TABLE_HI_LO[32].0));
    let tl = u.choose(LAST, tl, L::splat_bits(ATAN_TABLE_HI_LO[32].1));
    let (s, s_lo) = fast_two_sum(th, q);
    (s, (s_lo + tl) + (q_lo + (q * w) * c))
}

/// `atan(x)` for `|x| <= 1`.
#[inline(always)]
fn atan_short<L: Lanes>(x: L) -> L {
    let (hi, lo) = atan_unit_lanes(x.abs());
    (hi + lo).with_sign_of(x)
}

/// `atan(x)` for every `x` but a NaN.
#[inline(always)]
fn atan_long<L: Lanes>(x: L) -> L {
    let one = L::splat(1.0);
    // From 1e18 on, the result is pi/2, rounded.
    let ax = x.abs().smaller(L::splat(1.0e18));
    // Above 1, atan(ax) = pi/2 - atan(1 / ax).
    let inv = one / ax;
    let u = ax.choose(1.0, ax, inv);
    let (s, s_lo) = atan_unit_lanes(u);

    // [`atan_inv_hi_lo`]. Its normalization depends on the size of 1 / ax.
    let inv_lo = quotient((-inv).fma(ax, one), ax, inv);
    let (hi, lo) = fast_two_sum(s, s_lo);
    let (hi, lo) = (u.choose(0.015_625, s, hi), u.choose(0.015_625, s_lo, lo));
    let (hi, lo) = fast_two_sum(hi, lo + inv_lo / (one + inv * inv));
    let (w, w_lo) = fast_two_sum(L::splat(PI_2_HI), -hi);
    let outer = w + (w_lo + (L::splat(PI_2_LO) - lo));

    ax.choose(1.0, s + s_lo, outer).with_sign_of(x)
}

struct Atan;

impl Kernel<1> for Atan {
    const NS: f64 = 2.0;
    #[inline(always)]
    fn quick<L: Lanes>(x: L) -> ([L; 1], L) {
        ([atan_short(x)], x.abs_within(1.0))
    }
    #[inline(always)]
    fn full<L: Lanes>(x: L) -> ([L; 1], L) {
        // A NaN keeps its bits.
        let y = x.choose(f64::INFINITY, atan_long(x), x);
        ([y], L::splat(-0.0))
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [atan_certified(x)]
    }
}

/// `out[i] = atan_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them, for every argument. It is fastest
/// for arguments from `-1` to `1`.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn atan_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Atan, 1>(xs, [out]);
}

/// [`atan_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn atan_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_slice_parallel::<Atan>(xs, out);
}

/// The tangent of `asin(x)`. A NaN for `|x| > 1`.
#[inline(always)]
fn tan_of_asin<L: Lanes>(x: L) -> L {
    let one = L::splat(1.0);
    x / ((one - x) * (one + x)).sqrt()
}

struct Asin;

impl Kernel<1> for Asin {
    const NS: f64 = 3.0;
    #[inline(always)]
    fn quick<L: Lanes>(x: L) -> ([L; 1], L) {
        // The ratio is below 1 here.
        ([atan_short(tan_of_asin(x))], x.abs_within(0.7))
    }
    #[inline(always)]
    fn full<L: Lanes>(x: L) -> ([L; 1], L) {
        let y = atan_long(tan_of_asin(x));
        let y = x.abs().choose(1.0, y, L::splat(f64::NAN));
        ([y], L::splat(-0.0))
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::asin_certified(x)]
    }
}

/// `out[i] = asin_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them, for every argument. It is fastest
/// for arguments from `-0.7` to `0.7`.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn asin_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Asin, 1>(xs, [out]);
}

/// [`asin_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn asin_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_slice_parallel::<Asin>(xs, out);
}

/// The tangent of `acos(x) / 2`, which has no sign. A NaN for `|x| > 1`.
#[inline(always)]
fn tan_of_half_acos<L: Lanes>(x: L) -> L {
    let one = L::splat(1.0);
    (one - x).sqrt() / (one + x).sqrt()
}

struct Acos;

impl Kernel<1> for Acos {
    const NS: f64 = 3.0;
    #[inline(always)]
    fn quick<L: Lanes>(x: L) -> ([L; 1], L) {
        // The ratio is at most 1 here.
        let y = L::splat(2.0) * atan_short(tan_of_half_acos(x));
        ([y], x.within(0.0, 1.0))
    }
    #[inline(always)]
    fn full<L: Lanes>(x: L) -> ([L; 1], L) {
        let y = L::splat(2.0) * atan_long(tan_of_half_acos(x));
        let y = x.abs().choose(1.0, y, L::splat(f64::NAN));
        ([y], L::splat(-0.0))
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [crate::siam::acos_certified(x)]
    }
}

/// `out[i] = acos_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them, for every argument. It is fastest
/// for arguments from `0` to `1`.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn acos_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Acos, 1>(xs, [out]);
}

/// [`acos_certified_slice`] over chunks on the thread pool.
///
/// Without feature `par` this is the serial slice.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn acos_certified_slice_parallel(xs: &[f64], out: &mut [f64]) {
    map_slice_parallel::<Acos>(xs, out);
}

/// `out[i] = atan2_certified(ys[i], xs[i])`.
struct Atan2<'a> {
    ys: &'a [f64],
    xs: &'a [f64],
    out: &'a mut [f64],
}

impl Job for Atan2<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let (ys, last_y) = self.ys.as_chunks();
        let (xs, last_x) = self.xs.as_chunks();
        let (out, last) = self.out.as_chunks_mut();
        for ((y, x), out) in ys.iter().zip(xs).zip(out) {
            atan2_eight(E::load(y), E::load(x), out);
        }
        if !last.is_empty() {
            let mut eight = [0.0; 8];
            atan2_eight(
                E::load_part(last_y, 0.0),
                E::load_part(last_x, 1.0),
                &mut eight,
            );
            last.copy_from_slice(&eight[..last.len()]);
        }
    }
}

#[inline(always)]
fn atan2_eight<E: Eight>(y: E, x: E, out: &mut [f64; 8]) {
    let ratio = y / x;
    let angle = atan_long(ratio);
    // An x with a sign, -0.0 too, turns the angle by half a circle.
    let turned = angle + E::splat(core::f64::consts::PI).with_sign_of(y);
    E::blend(x.shr_bits::<63>(), angle, turned).store(out);
    // 0 / 0, inf / inf or a NaN
    if !ratio.abs_within(f64::INFINITY).all_negative() {
        atan2_special(y.lanes(), x.lanes(), out);
    }
}

/// The lanes without a ratio.
#[cold]
#[inline(never)]
fn atan2_special(ys: [f64; 8], xs: [f64; 8], out: &mut [f64; 8]) {
    for ((y, x), out) in ys.into_iter().zip(xs).zip(out) {
        if (y / x).is_nan() {
            *out = crate::siam::atan2_certified(y, x);
        }
    }
}

/// `out[i] = atan2_certified(ys[i], xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A pair of two zeros or two
/// infinities and one with a NaN are evaluated on their own.
///
/// # Panics
/// If the slices differ in length.
pub fn atan2_certified_slice(ys: &[f64], xs: &[f64], out: &mut [f64]) {
    assert!(
        ys.len() == xs.len() && ys.len() == out.len(),
        "slice lengths differ"
    );
    if fused() {
        return dispatch(Atan2 { ys, xs, out });
    }
    for ((&y, &x), out) in ys.iter().zip(xs).zip(out) {
        *out = crate::siam::atan2_certified(y, x);
    }
}

/// [`atan2_certified_slice`] on several threads, for slices that are worth it.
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
    let ns = 4.0 * out.len() as f64;
    crate::shared::for_rows(
        out,
        PART,
        ns,
        || (),
        |(), i, out| {
            let part = i * PART..i * PART + out.len();
            atan2_certified_slice(&ys[part.clone()], &xs[part], out);
        },
    );
}

/// Body of [`half_minus_atan_over_pi`].
#[inline(always)]
fn half_minus_atan_over_pi_inline(t: f64) -> f64 {
    if t.is_nan() {
        return t;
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
            a0.add(-chunk[0]);
            a1.add(-chunk[1]);
            a2.add(-chunk[2]);
            a3.add(-chunk[3]);
        }
        for &p in remainder {
            a0.add(-p);
        }
        a0.merge(a1);
        a2.merge(a3);
        a0.merge(a2);
        return a0.value();
    }
    let mut acc = Sum2::from_value(1.0);
    for &p in probs {
        acc.add(-p);
    }
    acc.value()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::check_limits;
    use crate::lanes::packed::testing::{Bits, on_every_isa};

    /// [`Atan2`] with an output of its own.
    #[derive(Clone, Copy)]
    struct Atan2Lanes<'a> {
        ys: &'a [f64],
        xs: &'a [f64],
    }

    impl Job for Atan2Lanes<'_> {
        type Out = alloc::vec::Vec<f64>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let mut out = alloc::vec![0.0; self.ys.len()];
            let (ys, xs) = (self.ys, self.xs);
            Atan2 {
                ys,
                xs,
                out: &mut out,
            }
            .run::<E>();
            out
        }
    }

    /// Vectors with arguments from all branches of a function, on every instruction set.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn mixed_arguments_match_scalar_on_every_instruction_set() {
        use crate::lanes::assert_isas_match_scalar;

        let ends = [0.0, 5.0e-324, 1.0, f64::MAX, f64::INFINITY, f64::NAN];
        for spread in [3, 9, 70, 1022] {
            let mut random = Bits(spread);
            let xs: alloc::vec::Vec<f64> = (0..3000)
                .map(|i| match i % 40 {
                    7 => ends[i / 40 % 6].copysign(random.number(1)),
                    _ => random.number(spread),
                })
                .collect();
            assert_isas_match_scalar::<Exp, 1>(&xs);
            assert_isas_match_scalar::<Expm1, 1>(&xs);
            assert_isas_match_scalar::<Ln, 1>(&xs);
            assert_isas_match_scalar::<LnFast, 1>(&xs);
            assert_isas_match_scalar::<Ln1p, 1>(&xs);
            assert_isas_match_scalar::<Atan, 1>(&xs);
            assert_isas_match_scalar::<Asin, 1>(&xs);
            assert_isas_match_scalar::<Acos, 1>(&xs);
        }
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
    fn exp_pair_lanes_are_good_to_64_bits() {
        assert_eq!(exp_pair_lanes(0.0), (1.0, 0.0));
        let mut bits = Bits(5);
        for _ in 0..20_000 {
            let x = 0.34 * bits.number(10);
            let ((hi, lo), (fine, fine_lo)) = (exp_pair_lanes(x), exp_fine_dd(x));
            let error = (hi - fine) + (lo - fine_lo);
            assert!(error.abs() <= pow2_normal(-64) * fine, "{x:e}: {error:e}");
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
        check_limits::<Ln1p, 1>(&limits, |t| t > -1.0 && t.is_finite());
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
        // Every pair of these numbers with both signs
        let mut some = alloc::vec::Vec::new();
        for v in [
            0.0,
            5.0e-324,
            f64::MIN_POSITIVE,
            1.0e-160,
            1.0e-9,
            0.5,
            63.0,
            64.0,
            65.0,
            1.0e18,
            1.0e160,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ] {
            some.extend([v, -v]);
        }
        let n = some.len();
        let ys: alloc::vec::Vec<f64> = (0..n * n).map(|i| some[i / n]).collect();
        let xs: alloc::vec::Vec<f64> = (0..n * n).map(|i| some[i % n]).collect();
        for (isa, out) in on_every_isa(Atan2Lanes { ys: &ys, xs: &xs }) {
            for ((&y, &x), got) in ys.iter().zip(&xs).zip(out) {
                let want = crate::siam::atan2_certified(y, x);
                assert_eq!(got.to_bits(), want.to_bits(), "{isa}: {y:e} {x:e}");
            }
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
        check_limits::<Asin, 1>(&[0.5, 0.7, 1.0, 0.984_375], |_| true);
        check_limits::<Acos, 1>(&[0.05, 1.0, -1.0, 0.0], |_| true);
        let xs = [
            -1.0,
            -0.5,
            -0.2,
            0.0,
            -0.0,
            0.05,
            0.25,
            0.5,
            0.9,
            1.0,
            1.1,
            f64::NAN,
        ];
        let mut a = [0.0; 12];
        let mut c = [0.0; 12];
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
        // The arctangent changes its formula where the ratio is 1, and the last entry of its
        // table begins at 63/64. Walk a window on each side.
        let mut edge = alloc::vec::Vec::new();
        for ratio in [0.984_375, 1.0, 1.0 / 0.984_375_f64] {
            let square = ratio * ratio;
            let asin_edge = ratio / crate::siam::sqrt_f64(1.0 + square);
            let acos_edge = (1.0 - square) / (1.0 + square);
            for base in [asin_edge, acos_edge] {
                let mut x: f64 = base;
                for _ in 0..64 {
                    x = x.next_down();
                }
                for _ in 0..128 {
                    edge.push(x);
                    edge.push(-x);
                    x = x.next_up();
                }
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
    fn atan_slice_matches_scalar() {
        let limits = [
            0.984_375,
            1.0 / 0.984_375,
            0.015_625,
            1.0e-8,
            2.0e-10,
            0.5,
            -0.5,
            1.0e18,
            1.0,
            2.0,
            64.0,
        ];
        check_limits::<Atan, 1>(&limits, |_| true);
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
            0.984_375,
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
        for seed in [1.0_f64, 0.984_375, 1.0 / 0.984_375, 1.01] {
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
        let limits = [-39.0, 45.0, EXPM1_TINY, 0.015625, 1.0, -1.0, 20.0];
        check_limits::<Expm1, 1>(&limits, |x| x < 45.0);
        let mut xs = alloc::vec::Vec::new();
        let mut v = -39.0_f64;
        while v < 45.0 {
            xs.push(v);
            v = if v == 0.0 { EXPM1_TINY } else { v * 1.7 + 0.01 };
            if xs.len() > 200 {
                break;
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
    fn ln_lanes_cover_positive_normal_numbers() {
        let limits = [0.0, f64::MIN_POSITIVE, f64::MAX, 0.6875, 1.375];
        check_limits::<Ln, 1>(&limits, |x| x.is_normal() && x > 0.0);
        check_limits::<LnFast, 1>(&limits, |x| x.is_normal() && x > 0.0);
    }

    #[test]
    fn ln_slice_matches_scalar_bits_at_every_power_of_two() {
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
        let mut out = alloc::vec![0.0; xs.len()];
        ln_certified_slice(&xs, &mut out);
        for (x, got) in xs.into_iter().zip(out) {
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

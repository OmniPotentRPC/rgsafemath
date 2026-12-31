// MIT License
// Copyright (c) 2026 Rohit Goswami

// Coefficients from scripts/certify/erfcx_mobius_certify.py, in ascending order.

pub(super) const P: [(u64, u64); 19] = [
    (0x3ff1_2f21_ddd9_f5e2, 0xbc99_62bf_736a_72fc),
    (0xc004_66d1_5433_63bc, 0xbc91_3f4a_7dea_1397),
    (0x4011_67dd_5798_9f9f, 0xbcbf_79f5_658e_16a2),
    (0xc014_90ff_c847_d44e, 0x3c74_5916_b826_c746),
    (0x4014_1324_751e_5e9b, 0xbca0_93dd_4dbd_b24e),
    (0xc00f_f0af_e885_986c, 0xbc84_9c20_125c_13e9),
    (0x4005_f388_1896_135e, 0xbc6e_e393_e0fc_5eb7),
    (0xbff9_cada_17a0_a2e1, 0x3c80_3761_581c_4a96),
    (0x3fea_83ac_138d_f2ef, 0x3c75_6a89_8572_2c46),
    (0xbfd7_8eca_dabb_195a, 0x3c79_b415_3d02_ea7a),
    (0x3fc2_341a_8816_dce0, 0xbc6f_08e7_6d64_aa33),
    (0xbfa8_157a_0ab3_a853, 0x3c30_ffd3_ea56_2688),
    (0x3f8b_1cc0_c2c8_1f18, 0xbc28_8cf7_7f68_a216),
    (0xbf69_6075_50c3_e385, 0xbc08_8928_076f_871d),
    (0x3f43_51bf_5ccc_1d75, 0xbbe8_0c7f_a24e_2354),
    (0xbf16_eef8_b367_9db8, 0x3bb1_3ae6_5a1f_84c5),
    (0x3ee3_fab7_cbbc_9957, 0x3b70_1ee0_7c0c_3fa9),
    (0xbea6_b28c_7ae3_113d, 0x3b38_0256_845a_f82a),
    (0x3e59_4758_289f_c06d, 0x3afb_b43b_7e12_e917),
];

pub(super) const Q: [(u64, u64); 19] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0xbff8_d4cd_e52f_0313, 0xbc85_aba1_3510_c519),
    (0x4001_cdd8_bb70_8ecd, 0xbcad_72ae_a517_f12a),
    (0xbffd_0979_a77c_e0bc, 0xbc93_d293_a0c2_a32a),
    (0x3ff6_5ad7_cf36_f0ff, 0xbc7c_5f51_51d0_2315),
    (0xbfe7_5aaf_cb2d_d9a0, 0x3c76_a890_4c2c_df26),
    (0x3fd8_1d2f_af8b_c8bb, 0x3c57_5262_3c52_1924),
    (0xbfc1_08cc_1d99_0366, 0xbc29_47aa_387d_6499),
    (0x3fa9_e36a_588d_4d8a, 0x3c38_ddff_9de8_f608),
    (0xbf88_3b34_df04_432f, 0x3c26_db78_891b_b1d9),
    (0x3f6d_858f_2e2e_c37f, 0x3be0_d1e3_da24_ddc2),
    (0xbf40_07d1_30a9_5af1, 0x3b6f_b43e_9cdf_7f82),
    (0x3f22_92d0_8f82_bccb, 0xbbc5_52f9_75ed_7111),
    (0xbedb_b9e4_c7da_2408, 0xbb79_6cf2_6c8e_f7e2),
    (0x3eca_4505_1c57_5b5b, 0xbb6c_e24b_3e73_b41e),
    (0x3e72_4186_c95f_969c, 0xbb0f_8f5e_971a_e17b),
    (0x3e62_46fa_57e0_68c7, 0x3b05_5522_ad7e_29fc),
    (0x3e15_93f1_fad5_f0b4, 0x3abc_9e97_10f6_6da8),
    (0x3dd6_c97b_2dca_c6b3, 0x3a7c_304b_b9b9_7aa4),
];

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Consolidated integration test binary for `rgsafemath-core`.

#[path = "adaptive.rs"]
mod adaptive;
#[path = "batched_trsm.rs"]
mod batched_trsm;
#[path = "binary128_api.rs"]
mod binary128_api;
#[path = "binary128_mpfr.rs"]
mod binary128_mpfr;
#[path = "binary128_products.rs"]
mod binary128_products;
#[path = "binary128_smoke.rs"]
mod binary128_smoke;
#[path = "dense_fence.rs"]
mod dense_fence;
#[path = "dense_flags.rs"]
mod dense_flags;
#[path = "dense_gemm.rs"]
mod dense_gemm;
#[path = "dense_level1.rs"]
mod dense_level1;
#[path = "dense_level23.rs"]
mod dense_level23;
#[path = "dense_passes.rs"]
mod dense_passes;
#[path = "dense_syrk.rs"]
mod dense_syrk;
#[path = "dense_trsm.rs"]
mod dense_trsm;
#[path = "exact_gemm_oracle.rs"]
mod exact_gemm_oracle;
#[path = "gth_dense.rs"]
mod gth_dense;
#[path = "interval_elementary.rs"]
mod interval_elementary;
#[path = "large_finite_sums.rs"]
mod large_finite_sums;
#[path = "proptest_oracle.rs"]
mod proptest_oracle;
#[path = "special_values.rs"]
mod special_values;
#[path = "vector_code_is_inlined.rs"]
mod vector_code_is_inlined;

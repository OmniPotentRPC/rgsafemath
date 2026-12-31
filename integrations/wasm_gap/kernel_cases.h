/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/* Shared inputs for the native, XLA FFI, and stable-ABI wasm bit checks. */
#pragma once

#include <stddef.h>
#include <stdint.h>

static const double k_cancel[] = {1.0e16, 1.0, -1.0e16};
static const double k_overflow[] = {1.0e308, 1.0e308};
static const double k_row[] = {1.0e16, 1.0, -1.0e16, 2.0, 3.0, 4.0};
static const double k_row_b[] = {1.0, 1.0, 1.0, 0.5, 0.5, 0.5};
static const double k_erfcx[] = {0.0, 1.0, 30.0};
static const double k_lambert[] = {0.0, 0.5};
static const double k_lse[] = {1.0, 2.0, 3.0};
static const double k_lse_rows[] = {1.0, 2.0, 3.0, 0.0, -1.0, 4.0};
static const float k_f32[] = {0.1f, -2.5f, 3.0e38f};
static const double k_A[] = {1.0e16, 1.0, 2.0, 3.0};
static const double k_B[] = {1.0, 0.0, -1.0e16, 1.0};
static const double k_C[] = {0.0, 0.0, 0.0, 0.0};
/* bfloat16 1.0 is the high 16 bits of f32 1.0. */
static const uint16_t k_bf16_one_one[] = {0x3f80u, 0x3f80u};

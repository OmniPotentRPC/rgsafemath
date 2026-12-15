/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/**
 * @file rgsafemath_highway.h
 * @brief Portable Google Highway multi-ISA runtime-dispatched SIMD backend for
 *        rgsafemath (SSE4 / AVX2 / AVX-512 / AVX3_ZEN4 / NEON / SVE / RVV / WASM).
 *
 * Compiles one single target-agnostic `hn::*` implementation across all CPU
 * vector ISAs via `hwy/foreach_target.h` + `HWY_DYNAMIC_DISPATCH` with
 * `-ffp-contract=off` (matching `OmniPotentRPC/rgpot`), eliminating hand-written
 * per-architecture intrinsics for C/C++ consumers.
 */
#ifndef RGSAFEMATH_HIGHWAY_H
#define RGSAFEMATH_HIGHWAY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Returns the active Google Highway runtime target name (e.g. "AVX3_ZEN4"). */
const char *rgsafemath_hwy_target_name(void);

/** Portable Highway SIMD 106-bit Ogita-Rump-Oishi Sum2. */
double rgsafemath_hwy_sum2(const double *xs, size_t n);

/** Portable Highway SIMD 106-bit Ogita-Rump-Oishi Dot2. */
double rgsafemath_hwy_dot2(const double *x, const double *y, size_t n);

/** Portable Highway SIMD single-branch Mobius (11,11) erfcx (< 0.508 ULP). */
void rgsafemath_hwy_erfcx_slice(const double *xs, double *out, size_t n);

/** Portable Highway SIMD Sollya degree-6 exp (< 0.501 ULP). */
void rgsafemath_hwy_exp_slice(const double *xs, double *out, size_t n);

/** Portable Highway SIMD Kassam-Trefethen phi1 (< 0.517 ULP). */
void rgsafemath_hwy_phi1_slice(const double *xs, double *out, size_t n);

/** Portable Highway SIMD Kassam-Trefethen phi2 (< 0.513 ULP). */
void rgsafemath_hwy_phi2_slice(const double *xs, double *out, size_t n);

/** Portable Highway SIMD Blanchard-Higham-Higham log_sum_exp. */
double rgsafemath_hwy_log_sum_exp(const double *xs, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_HIGHWAY_H */

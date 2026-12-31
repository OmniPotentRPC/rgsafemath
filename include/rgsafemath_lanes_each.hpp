// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Compile one file for every set of lanes. Define RGSAFEMATH_LANES_EACH as the
// file to include, then include this header at file scope. The file is read
// once per set, with RGSAFEMATH_LANES_NAME naming the set and
// RGSAFEMATH_LANES_WIDTH its number of lanes:
//
//     namespace mine { namespace RGSAFEMATH_LANES_NAME {
//     using namespace rgsafemath::lanes::RGSAFEMATH_LANES_NAME;
//     static inline void halve(double *x) { (Pack::load(x) * 0.5).store(x); }
//     } }
//
// RGSAFEMATH_LANES_PICK(mine, halve(x)) then returns the call for the widest
// set on the processor. Headers that the file needs are included before this
// one, because this one changes the instruction set of everything it reads.
#ifndef RGSAFEMATH_LANES_EACH
#error "define RGSAFEMATH_LANES_EACH as the file to compile for each set of lanes"
#endif

#if defined(__x86_64__) && defined(__GNUC__) && !defined(RGSAFEMATH_LANES_SCALAR)

#define RGSAFEMATH_LANES_NAME sse2
#define RGSAFEMATH_LANES_WIDTH 2
#include RGSAFEMATH_LANES_EACH
#undef RGSAFEMATH_LANES_NAME
#undef RGSAFEMATH_LANES_WIDTH

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,popcnt"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,popcnt")
#endif
#define RGSAFEMATH_LANES_NAME avx2
#define RGSAFEMATH_LANES_WIDTH 4
#include RGSAFEMATH_LANES_EACH
#undef RGSAFEMATH_LANES_NAME
#undef RGSAFEMATH_LANES_WIDTH
#if defined(__clang__)
#pragma clang attribute pop
#pragma clang attribute push(__attribute__((target("avx512f,avx512dq,avx2,fma,popcnt"))), apply_to = function)
#else
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx2,fma,popcnt")
#endif
#define RGSAFEMATH_LANES_NAME avx512
#define RGSAFEMATH_LANES_WIDTH 8
#include RGSAFEMATH_LANES_EACH
#undef RGSAFEMATH_LANES_NAME
#undef RGSAFEMATH_LANES_WIDTH
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif

#else

#define RGSAFEMATH_LANES_NAME scalar
#define RGSAFEMATH_LANES_WIDTH 1
#include RGSAFEMATH_LANES_EACH
#undef RGSAFEMATH_LANES_NAME
#undef RGSAFEMATH_LANES_WIDTH

#endif

#undef RGSAFEMATH_LANES_EACH

/* MIT License
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Parts of the random searches sweep_hard_cases.c and sweep_statistics.c: binary64 numbers
 * drawn uniformly from the bit patterns of an interval, the error in units of the last
 * place, and the list of the worst inputs.
 */

#ifndef RGSAFEMATH_RANDOM_SEARCH_H
#define RGSAFEMATH_RANDOM_SEARCH_H

#include <float.h>
#include <math.h>
#include <quadmath.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { KEEP = 8, MAX_ARGUMENTS = 3 };

typedef struct {
  double lo;
  double hi;
} interval;

typedef struct {
  double x[MAX_ARGUMENTS]; /* unused ones are 0 */
  double ulp;
} hard_case;

/* clang-format off */
/* ulp_error_S in the type T, whose math functions end in S. */
#define DEFINE_ULP_ERROR(T, S)                                                                     \
  /* Error beyond `absolute` in binary64 ulps of the binade that holds `exact`. */                 \
  static double ulp_error_##S(double got, T exact, double absolute) {                              \
    int e;                                                                                         \
    if (got == exact) {                                                                            \
      return 0.0;                                                                                  \
    }                                                                                              \
    if (!isfinite(got) || !isfinite(exact) || exact == 0) {                                        \
      return HUGE_VAL;                                                                             \
    }                                                                                              \
    (void)frexp##S(exact, &e);                                                                     \
    e = e - DBL_MANT_DIG < -1074 ? -1074 : e - DBL_MANT_DIG;                                       \
    return (double)ldexp##S(fdim##S(fabs##S(got - exact), absolute), -e);                          \
  }
/* clang-format on */

static uint64_t to_bits(double x) {
  uint64_t bits;
  memcpy(&bits, &x, sizeof bits);
  return bits;
}

static double from_bits(uint64_t bits) {
  double x;
  memcpy(&x, &bits, sizeof x);
  return x;
}

static uint64_t splitmix64(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
  z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
  return z ^ (z >> 31);
}

/* True for an interval that does not hold 0, so that its bit patterns are consecutive
 * integers. */
static int is_one_signed(interval range) {
  return range.lo < range.hi && (range.lo > 0.0 || range.hi < 0.0);
}

/* A binary64 number of [range.lo, range.hi), each with equal probability. */
static double draw(uint64_t *state, interval range) {
  const uint64_t first = to_bits(range.lo);
  const uint64_t last = to_bits(range.hi);
  const uint64_t count = range.lo > 0.0 ? last - first : first - last;
  const uint64_t offset = (uint64_t)(((unsigned __int128)splitmix64(state) * count) >> 64);
  return from_bits(range.lo > 0.0 ? first + offset : first - offset);
}

/* Puts `found` into the list, which is sorted by the error and holds no input twice. */
static void keep_worst(hard_case worst[KEEP], const hard_case *found) {
  int i = KEEP - 1;
  if (found->ulp <= worst[i].ulp) {
    return;
  }
  for (int k = 0; k < KEEP; ++k) {
    if (worst[k].ulp > 0.0 && memcmp(worst[k].x, found->x, sizeof found->x) == 0) {
      return;
    }
  }
  while (i > 0 && worst[i - 1].ulp < found->ulp) {
    worst[i] = worst[i - 1];
    --i;
  }
  worst[i] = *found;
}

/* One line per input: the error, the bit patterns, the numbers. */
static void print_worst(const hard_case worst[KEEP], int arguments) {
  for (int i = 0; i < KEEP && worst[i].ulp > 0.0; ++i) {
    printf("  %.6f", worst[i].ulp);
    for (int k = 0; k < arguments; ++k) {
      printf("  0x%016llX", (unsigned long long)to_bits(worst[i].x[k]));
    }
    for (int k = 0; k < arguments; ++k) {
      printf("  %.17g", worst[i].x[k]);
    }
    putchar('\n');
  }
  fflush(stdout);
}

#endif

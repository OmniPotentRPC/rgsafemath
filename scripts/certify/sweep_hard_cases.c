/* MIT License
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Dense random search for the least accurate inputs of the certified scalar kernels.
 *
 * The grids of verify_ulp.py and audit_v020_binary_ulp.py are too coarse to reach the
 * worst inputs. This program draws binary64 numbers uniformly from the bit patterns of
 * an interval, so each binade in it gets the same number of points, and prints the
 * inputs with the largest error. A long double reference screens every sample. A
 * __float128 reference measures each one that could enter the list.
 *
 * hard_cases.json records the inputs found. The two Python scripts evaluate them again
 * with 256-bit mpmath.
 *
 * long double needs a significand of at least 64 bits (x86-64 System V), and __float128
 * needs GCC's libquadmath.
 *
 * Build, from the repository root after cargo build --release:
 *   gcc -O2 -ffp-contract=off -Iinclude scripts/certify/sweep_hard_cases.c \
 *       -Ltarget/release -lrgsafemath -lquadmath -lm -o sweep_hard_cases
 *
 * Usage:
 *   export LD_LIBRARY_PATH=target/release
 *   ./sweep_hard_cases ln1p 100000000                 every interval of ln1p
 *   ./sweep_hard_cases ln1p 1000000000 1 -0.5 -0.25   one interval, seed 1
 *
 * Each kernel splits its domain where its algorithm changes branch.
 */

#include <float.h>
#include <math.h>
#include <quadmath.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rgsafemath.h"

#if LDBL_MANT_DIG < 64
#error "long double must carry at least 64 significand bits"
#endif

enum { KEEP = 8, MAX_INTERVALS = 13 };

/* Above the error of every long double reference below, in binary64 ulps. */
#define SCREEN_MARGIN 0.004

/* log_add_exp runs with one argument held here. The larger argument is then positive, so
 * the two terms never cancel, and small enough that the final addition rounds in the
 * binade of ln1p(exp(lo - hi)). */
#define LOG_ADD_EXP_B 0x1p-6

typedef struct {
  double lo;
  double hi;
} interval;

typedef struct {
  const char *name;
  double (*kernel)(double);
  long double (*screen)(double);
  __float128 (*exact)(double);
  double absolute;                   /* taken off the error before it is counted in ulps */
  interval intervals[MAX_INTERVALS]; /* the first with lo == hi ends the list */
} certified_kernel;

typedef struct {
  double x;
  double ulp;
} hard_case;

/* clang-format off */
/* Every reference in the type T, whose math functions end in S. TERMS is the length of
 * the power series used below 1. */
#define DEFINE_REFERENCES(T, S, TERMS)                                                             \
  static T ref_ln_##S(double x) { return log##S(x); }                                              \
  static T ref_ln1p_##S(double t) { return log1p##S(t); }                                          \
  static T ref_exp_##S(double x) { return exp##S(x); }                                             \
  static T ref_expm1_##S(double x) { return expm1##S(x); }                                         \
  static T ref_atan_##S(double x) { return atan##S(x); }                                           \
  static T ref_erf_##S(double x) { return erf##S(x); }                                             \
  static T ref_erfc_##S(double x) { return erfc##S(x); }                                           \
                                                                                                   \
  static T ref_log1mexp_##S(double a) {                                                            \
    const T v = a;                                                                                 \
    return v <= (T)M_LN2q ? log##S(-expm1##S(-v)) : log1p##S(-exp##S(-v));                         \
  }                                                                                                \
                                                                                                   \
  /* 1/2 - atan(t)/pi is the angle of (t, 1) over pi. */                                           \
  static T ref_half_minus_atan_over_pi_##S(double t) {                                             \
    return atan2##S(1, t) / (T)M_PIq;                                                              \
  }                                                                                                \
                                                                                                   \
  static T ref_phi1_##S(double x) { return expm1##S(x) / (T)x; }                                   \
                                                                                                   \
  static T ref_phi2_##S(double x) {                                                                \
    const T v = x;                                                                                 \
    T sum = 1;                                                                                     \
    if (fabs(x) >= 1.0) {                                                                          \
      return (expm1##S(v) - v) / (v * v);                                                          \
    }                                                                                              \
    for (int k = TERMS; k > 2; --k) { /* sum of v^j / (j + 2)! by Horner's rule */                 \
      sum = 1 + sum * v / k;                                                                       \
    }                                                                                              \
    return sum / 2;                                                                                \
  }                                                                                                \
                                                                                                   \
  /* cos(pi (r + n/2)) or, one quarter turn behind it, sin. x - n/2 is exact. */                   \
  static T quarter_turns_##S(double x, long long quarters) {                                       \
    const double n = nearbyint(2.0 * x);                                                           \
    const T angle = (T)M_PIq * (x - 0.5 * n);                                                      \
    switch (((long long)n + quarters) & 3) {                                                       \
      case 0:                                                                                      \
        return cos##S(angle);                                                                      \
      case 1:                                                                                      \
        return -sin##S(angle);                                                                     \
      case 2:                                                                                      \
        return -cos##S(angle);                                                                     \
      default:                                                                                     \
        return sin##S(angle);                                                                      \
    }                                                                                              \
  }                                                                                                \
  static T ref_cospi_##S(double x) { return quarter_turns_##S(x, 0); }                             \
  static T ref_sinpi_##S(double x) { return quarter_turns_##S(x, -1); }                            \
                                                                                                   \
  /* sinh(x) / x, the first output of sinhc_pair. */                                               \
  static T ref_sinhc_##S(double x) { return sinh##S(x) / (T)x; }                                   \
                                                                                                   \
  /* (x cosh(x) - sinh(x)) / x^3, the second output of sinhc_pair. */                              \
  static T ref_sinhc_e_##S(double x) {                                                             \
    const T v = x;                                                                                 \
    T sum = 1;                                                                                     \
    if (fabs(x) >= 1.0) {                                                                          \
      return (v * cosh##S(v) - sinh##S(v)) / (v * v * v);                                          \
    }                                                                                              \
    for (int k = TERMS / 2; k > 0; --k) { /* sum of 2 k v^(2 k - 2) / (2 k + 1)! */                \
      sum = 1 + sum * v * v / (2 * k * (2 * k + 3));                                               \
    }                                                                                              \
    return sum / 3;                                                                                \
  }                                                                                                \
                                                                                                   \
  static T ref_log_add_exp_##S(double x) {                                                         \
    const T hi = fmax(x, LOG_ADD_EXP_B);                                                           \
    const T lo = fmin(x, LOG_ADD_EXP_B);                                                           \
    return hi + log1p##S(exp##S(lo - hi));                                                         \
  }                                                                                                \
                                                                                                   \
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

DEFINE_REFERENCES(long double, l, 24)
DEFINE_REFERENCES(__float128, q, 36)

/* These need __float128 already for the screening. */
#define SCREEN_IN_FLOAT128(NAME) \
  static long double ref_##NAME##_l(double x) { return (long double)ref_##NAME##_q(x); }
/* clang-format on */

/* ln(sinh(x)) vanishes at x = asinh(1), where long double keeps too few digits. */
static __float128 ref_log_sinh_q(double x) {
  const __float128 v = x;
  return x < 64.0 ? logq(sinhq(v)) : v - M_LN2q;
}
SCREEN_IN_FLOAT128(log_sinh)

static __float128 ref_erfcx_q(double x) {
  const __float128 v = x;
  __float128 term = 1;
  __float128 sum = 1;
  if (x < 100.0) {
    return expq(v * v) * erfcq(v); /* v * v is exact */
  }
  for (int k = 1; k <= 8; ++k) { /* asymptotic series in 1 / (2 x^2) */
    term *= -(2 * k - 1) / (2 * v * v);
    sum += term;
  }
  return sum / (v * sqrtq(M_PIq));
}
SCREEN_IN_FLOAT128(erfcx)

/* The derivative of erfcx, whose two terms agree in their first 2 log2(x) bits. */
static __float128 ref_erfcx_deriv_q(double x) {
  const __float128 v = x;
  __float128 term = 1;
  __float128 sum = 1;
  if (x < 100.0) {
    return 2 * v * ref_erfcx_q(x) - M_2_SQRTPIq;
  }
  for (int k = 1; k <= 8; ++k) {
    term *= -(2 * k + 1) / (2 * v * v);
    sum += term;
  }
  return -sum / (v * v * sqrtq(M_PIq));
}
SCREEN_IN_FLOAT128(erfcx_deriv)

/* Two Halley steps on w exp(w) = z from the binary64 result. */
static __float128 lambert_w(double z, double start) {
  __float128 w = start;
  for (int k = 0; k < 2; ++k) {
    const __float128 e = expq(w);
    const __float128 f = w * e - z;
    const __float128 p = w + 1;
    w -= f / (e * p - (p + 1) * f / (2 * p));
  }
  return w;
}

static __float128 ref_lambert_w0_q(double z) {
  return lambert_w(z, rgsafemath_lambert_w0_certified(z));
}
SCREEN_IN_FLOAT128(lambert_w0)

static __float128 ref_lambert_wm1_q(double z) {
  return lambert_w(z, rgsafemath_lambert_wm1_certified(z));
}
SCREEN_IN_FLOAT128(lambert_wm1)

/* ln|Gamma(x)|. For x < 0 the reflection keeps an absolute error of about 1e-32, which is
 * not enough next to the zeros there. */
static __float128 ref_ln_gamma_q(double x) {
  const __float128 v = x;
  if (x > 0.0) {
    return lgammaq(v);
  }
  return logq(M_PIq / fabsq(v * ref_sinpi_q(x))) - lgammaq(-v);
}
SCREEN_IN_FLOAT128(ln_gamma)

static __float128 ref_normal_sf_q(double x) { return erfcq(x * M_SQRT1_2q) / 2; }
SCREEN_IN_FLOAT128(normal_sf)

static __float128 normal_density(__float128 x) { return expq(-x * x / 2) / sqrtq(2 * M_PIq); }
static __float128 ref_normal_pdf_q(double x) { return normal_density(x); }
SCREEN_IN_FLOAT128(normal_pdf)

/* Two Halley steps on the probability of the shorter tail from the binary64 result. */
static __float128 ref_normal_quantile_q(double p) {
  const __float128 tail = p < 0.5 ? (__float128)p : 1 - (__float128)p; /* exact */
  __float128 x = fabs(rgsafemath_normal_quantile_certified(p));
  for (int k = 0; k < 2; ++k) {
    const __float128 z = x * M_SQRT1_2q;
    const __float128 excess = tail > 0.25 ? 0.5 - tail - erfq(z) / 2 : erfcq(z) / 2 - tail;
    const __float128 step = excess / normal_density(x);
    x += step / (1 - x * step / 2);
  }
  return p < 0.5 ? -x : x;
}
SCREEN_IN_FLOAT128(normal_quantile)

static double erfcx_deriv(double x) {
  const double y = rgsafemath_erfcx_certified(x);
  double d = 0.0;
  rgsafemath_erfcx_deriv_slice(&x, &y, &d, 1);
  return d;
}

static double sinhc(double x) {
  double s, e;
  rgsafemath_sinhc_pair(x, &s, &e);
  return s;
}

static double sinhc_e(double x) {
  double s, e;
  rgsafemath_sinhc_pair(x, &s, &e);
  return e;
}

static double log_add_exp(double x) {
  return rgsafemath_log_add_exp_certified(x, LOG_ADD_EXP_B);
}

#define KERNEL(NAME, FUNCTION) #NAME, FUNCTION, ref_##NAME##_l, ref_##NAME##_q, 0.0

static const certified_kernel KERNELS[] = {
    {KERNEL(ln, rgsafemath_ln_certified),
     {{DBL_TRUE_MIN, 0x1p-10},
      {0x1p-10, 0.25},
      {0.25, 0.5},
      {0.5, 0.75},
      {0.75, 1.0},
      {1.0, 1.25},
      {1.25, 2.0},
      {2.0, 64.0},
      {64.0, DBL_MAX}}},
    {KERNEL(ln1p, rgsafemath_ln1p_certified),
     {{-0x1.fffffffffffffp-1, -0.75},
      {-0.75, -0.5},
      {-0.5, -0.25},
      {-0.25, -0x1p-30},
      {0x1p-30, 0.25},
      {0.25, 1.0},
      {1.0, 3.0},
      {3.0, 64.0},
      {64.0, DBL_MAX}}},
    {KERNEL(log1mexp, rgsafemath_log1mexp),
     {{DBL_MIN, 0x1p-7},
      {0x1p-7, 0.28768207245178096},
      {0.28768207245178096, 0.69314718055994529},
      {0.69314718055994529, 1.3862943611198906},
      {1.3862943611198906, 2.8},
      {2.8, 708.0}}},
    {KERNEL(log_sinh, rgsafemath_log_sinh_positive),
     {{DBL_TRUE_MIN, 1e-4},
      {1e-4, 0.5},
      {0.5, 0.85},
      {0.92, 3.0},
      {3.0, 23.0},
      {23.0, DBL_MAX}}},
    {KERNEL(exp, rgsafemath_exp_certified),
     {{-745.13, -708.4}, {-708.4, -1.0}, {-1.0, -0x1p-30}, {0x1p-30, 1.0}, {1.0, 709.78}}},
    {KERNEL(expm1, rgsafemath_expm1_certified),
     {{-39.0, -0.5},
      {-0.5, -0.010830424696249145},
      {-0.010830424696249145, -0x1p-54},
      {0x1p-54, 0.010830424696249145},
      {0.010830424696249145, 0.5},
      {0.5, 45.0},
      {45.0, 709.78}}},
    {KERNEL(atan, rgsafemath_atan_certified),
     {{0x1p-54, 1e-8}, {1e-8, 0x1p-6}, {0x1p-6, 1.0}, {1.0, 64.0}, {64.0, 1e18}}},
    {KERNEL(half_minus_atan_over_pi, rgsafemath_half_minus_atan_over_pi),
     {{-1e18, -1.0},
      {-1.0, -0x1p-54},
      {0x1p-54, 1.0},
      {1.0, 64.0},
      {64.0, 1e150},
      {1e150, 5e307},
      {5e307, DBL_MAX}}},
    {KERNEL(erfcx, rgsafemath_erfcx_certified),
     {{-26.6, -6.5},
      {-6.5, -0x1p-40},
      {0x1p-40, 0.125},
      {0.125, 3.0},
      {3.0, 64.0},
      {64.0, 1e15},
      {1e15, 1e150}}},
    /* Below x = 10 the two terms cancel. Above 1e152 the correction term underflows, and
       above 5e153 the result is subnormal. */
    {KERNEL(erfcx_deriv, erfcx_deriv),
     {{10.0, 11.0}, {11.0, 16.0}, {16.0, 1e3}, {1e3, 1e152}, {1e152, 1e162}}},
    {KERNEL(erfc, rgsafemath_erfc_certified),
     {{-6.5, -0.5},
      {-0.5, -0x1p-54},
      {0x1p-54, 0.5},
      {0.5, 6.0},
      {6.0, 26.5},
      {26.5, 27.22}}},
    {KERNEL(erf, rgsafemath_erf_certified),
     {{DBL_MIN, 0x1p-27}, {0x1p-27, 0.5}, {0.5, 1.0}, {1.0, 6.0}}},
    {KERNEL(lambert_w0, rgsafemath_lambert_w0_certified),
     {{-0.36787944117144228, -0.32},
      {-0.32, -0.05},
      {-0.05, -0x1p-54},
      {0x1p-54, 0.05},
      {0.05, 1.0},
      {1.0, 64.0},
      {64.0, 1e100},
      {1e100, 1e298},
      {1e298, DBL_MAX}}},
    {KERNEL(lambert_wm1, rgsafemath_lambert_wm1_certified),
     {{-0.36787944117144228, -0.32},
      {-0.32, -0x1p-10},
      {-0x1p-10, -1e-292},
      {-1e-292, -DBL_TRUE_MIN}}},
    {KERNEL(phi1, rgsafemath_phi1_certified),
     {{-1e300, -64.0},
      {-64.0, -40.0},
      {-40.0, -0.5},
      {-0.5, -0.0625},
      {-0.0625, -0x1p-54},
      {0x1p-54, 0.0625},
      {0.0625, 0.5},
      {0.5, 40.0},
      {40.0, 709.0},
      {709.0, 716.35}}},
    {KERNEL(phi2, rgsafemath_phi2_certified),
     {{-1e150, -64.0},
      {-64.0, -40.0},
      {-40.0, -0.5},
      {-0.5, -0.0625},
      {-0.0625, -0x1p-54},
      {0x1p-54, 0.0625},
      {0.0625, 0.5},
      {0.5, 40.0},
      {40.0, 709.0},
      {709.0, 722.9}}},
    {KERNEL(sinpi, rgsafemath_sinpi_certified),
     {{DBL_TRUE_MIN, 0x1p-54},
      {0x1p-54, 0x1p-10},
      {0x1p-10, 0.25},
      {0.25, 0.75},
      {0.75, 1.25},
      {1.25, 2.0},
      {2.0, 0x1p52}}},
    {KERNEL(cospi, rgsafemath_cospi_certified),
     {{0x1p-54, 0x1p-10},
      {0x1p-10, 0.25},
      {0.25, 0.75},
      {0.75, 1.25},
      {1.25, 2.0},
      {2.0, 0x1p52}}},
    {KERNEL(sinhc, sinhc), {{0x1p-30, 1.0}, {1.0, 680.0}, {680.0, 717.0}}},
    {KERNEL(sinhc_e, sinhc_e), {{0x1p-30, 1.0}, {1.0, 680.0}, {680.0, 723.6}}},
    {KERNEL(log_add_exp, log_add_exp),
     {{-745.0, -40.0},
      {-40.0, -1.4},
      {-1.4, -0x1p-30},
      {0x1p-30, 0x1p-6},
      {0x1p-6, 1.4},
      {1.4, 745.0}}},
    /* No interval holds a zero of ln|Gamma| but 1 and 2. */
    {KERNEL(ln_gamma, rgsafemath_ln_gamma_certified),
     {{DBL_TRUE_MIN, 0x1p-60},
      {0x1p-60, 0.5},
      {0.5, 1.0},
      {1.0, 1.5},
      {1.5, 2.0},
      {2.0, 2.5},
      {2.5, 8.0},
      {8.0, 64.0},
      {64.0, 2.5e305},
      {-2.0, -1.0},
      {-1.0, -DBL_TRUE_MIN},
      {-100.0, -18.0},
      {-0x1p52, -18.0}}},
    /* Two zeros between any two poles. The error next to them is absolute. */
    {"ln_gamma_negative",
     rgsafemath_ln_gamma_certified,
     ref_ln_gamma_l,
     ref_ln_gamma_q,
     0x1p-63,
     {{-3.0, -2.0}, {-4.0, -3.0}, {-6.0, -4.0}, {-10.0, -6.0}, {-18.0, -10.0}}},
    {KERNEL(normal_sf, rgsafemath_normal_sf_certified),
     {{-8.3, -0.7},
      {-0.7, -0x1p-60},
      {0x1p-60, 0.7},
      {0.7, 8.0},
      {8.0, 37.5},
      {37.5, 38.48}}},
    {KERNEL(normal_pdf, rgsafemath_normal_pdf_certified),
     {{0x1p-60, 1.0}, {1.0, 8.0}, {8.0, 37.5}, {37.5, 38.57}}},
    {KERNEL(normal_quantile, rgsafemath_normal_quantile_certified),
     {{DBL_TRUE_MIN, 1e-300},
      {1e-300, 1.4e-11},
      {1.4e-11, 0.075},
      {0.075, 0.25},
      {0.25, 0.5},
      {0.5, 0.75},
      {0.75, 1.0}}},
};

static const certified_kernel *find_kernel(const char *name) {
  for (size_t i = 0; i < sizeof KERNELS / sizeof KERNELS[0]; ++i) {
    if (strcmp(KERNELS[i].name, name) == 0) {
      return &KERNELS[i];
    }
  }
  return NULL;
}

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

/* A binary64 number of [range.lo, range.hi), each with equal probability. The
 * interval must not hold 0, so its bit patterns are consecutive integers. */
static double draw(uint64_t *state, interval range) {
  const uint64_t first = to_bits(range.lo);
  const uint64_t last = to_bits(range.hi);
  const uint64_t count = range.lo > 0.0 ? last - first : first - last;
  const uint64_t offset = (uint64_t)(((unsigned __int128)splitmix64(state) * count) >> 64);
  return from_bits(range.lo > 0.0 ? first + offset : first - offset);
}

static void keep_worst(hard_case worst[KEEP], double x, double ulp) {
  int i = KEEP - 1;
  if (ulp <= worst[i].ulp) {
    return;
  }
  for (int k = 0; k < KEEP; ++k) {
    if (worst[k].ulp > 0.0 && worst[k].x == x) {
      return;
    }
  }
  while (i > 0 && worst[i - 1].ulp < ulp) {
    worst[i] = worst[i - 1];
    --i;
  }
  worst[i].x = x;
  worst[i].ulp = ulp;
}

static void sweep(const certified_kernel *f, interval range, unsigned long long n,
                  uint64_t *state) {
  hard_case worst[KEEP] = {{0.0, 0.0}};
  unsigned long long above_one = 0;
  for (unsigned long long k = 0; k < n; ++k) {
    const double x = draw(state, range);
    const double y = f->kernel(x);
    double ulp = ulp_error_l(y, f->screen(x), f->absolute);
    if (ulp + SCREEN_MARGIN > worst[KEEP - 1].ulp) {
      ulp = ulp_error_q(y, f->exact(x), f->absolute);
      keep_worst(worst, x, ulp);
    }
    above_one += ulp > 1.0;
  }
  printf("%s [%.17g, %.17g) N=%llu above_1_ulp=%llu\n", f->name, range.lo, range.hi, n, above_one);
  for (int i = 0; i < KEEP && worst[i].ulp > 0.0; ++i) {
    printf("  %.6f  0x%016llX  %.17g\n", worst[i].ulp, (unsigned long long)to_bits(worst[i].x),
           worst[i].x);
  }
  fflush(stdout);
}

int main(int argc, char **argv) {
  const certified_kernel *f;
  unsigned long long n;
  uint64_t state;

  if (argc != 3 && argc != 4 && argc != 6) {
    fprintf(stderr, "usage: %s KERNEL N [SEED [LO HI]]\nkernels:", argv[0]);
    for (size_t i = 0; i < sizeof KERNELS / sizeof KERNELS[0]; ++i) {
      fprintf(stderr, " %s", KERNELS[i].name);
    }
    fputc('\n', stderr);
    return 2;
  }
  f = find_kernel(argv[1]);
  if (f == NULL) {
    fprintf(stderr, "unknown kernel: %s\n", argv[1]);
    return 2;
  }
  n = strtoull(argv[2], NULL, 10);
  state = argc > 3 ? strtoull(argv[3], NULL, 10) : 1;
  if (argc == 6) {
    const interval range = {strtod(argv[4], NULL), strtod(argv[5], NULL)};
    if (!(range.lo < range.hi) || !(range.lo > 0.0 || range.hi < 0.0)) {
      fprintf(stderr, "need LO < HI on the same side of 0\n");
      return 2;
    }
    sweep(f, range, n, &state);
    return 0;
  }
  for (int i = 0; i < MAX_INTERVALS && f->intervals[i].lo < f->intervals[i].hi; ++i) {
    sweep(f, f->intervals[i], n, &state);
  }
  return 0;
}

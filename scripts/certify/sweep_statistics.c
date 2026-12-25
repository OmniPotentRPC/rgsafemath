/* MIT License
 * Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Dense random search for the least accurate inputs of the functions of statistics.rs
 * with more than one argument, and of log_sum_exp. sweep_hard_cases.c does the same for one
 * argument.
 *
 * Every argument is drawn uniformly from the bit patterns of its interval, so each binade
 * in it gets the same number of points. A __float128 reference measures each sample. It is
 * good for parameters up to about 1e9 of the incomplete beta and gamma functions and the
 * Student t distribution. statistics_oracles.py covers the others with 256-bit mpmath.
 *
 * Build, from the repository root after cargo build --release:
 *   gcc -O2 -ffp-contract=off -Iinclude scripts/certify/sweep_statistics.c \
 *       -Ltarget/release -lrgsafemath -lquadmath -lm -o sweep_statistics
 *
 * Usage:
 *   export LD_LIBRARY_PATH=target/release
 *   ./sweep_statistics ln_beta 10000000                 every box of ln_beta
 *   ./sweep_statistics ln_beta 100000000 1 0.5 1 1 4    one box, seed 1
 *
 * The boxes of a function follow the branches of its algorithm.
 */

#include <stdlib.h>

#include "random_search.h"
#include "rgsafemath.h"

enum { MAX_BOXES = 16 };

typedef struct {
  const char *name;
  int arguments;
  double (*error)(double *x);               /* in ulps; replaces an argument in other units */
  interval boxes[MAX_BOXES][MAX_ARGUMENTS]; /* the first with lo == hi ends the list */
} statistics_function;

DEFINE_ULP_ERROR(__float128, q)

/* ln Gamma(x) - (x - 1/2) ln(x) + x - ln(2 pi) / 2 for x >= 1e5 */
static __float128 stirling_correction(__float128 x) {
  const __float128 w = 1 / (x * x);
  return (1 - w * (1 - w * (2 - w * 3 / 2) / 7) / 30) / (12 * x);
}

/* ln Gamma(b) - ln Gamma(a + b) for b >= 1e5 */
static __float128 ln_gamma_drop(__float128 a, __float128 b) {
  const __float128 s = a + b;
  return a - (s - 0.5) * log1pq(a / b) - a * logq(b) + stirling_correction(b) -
         stirling_correction(s);
}

/* ln B(a, b). The three values of ln Gamma cancel for a large b. Stirling's formula, with
 * its large terms cancelled by hand, replaces two of them there. */
static __float128 ref_ln_beta(double x, double y) {
  const __float128 a = fmin(x, y);
  const __float128 b = fmax(x, y);
  if (b < 1e5) {
    return lgammaq(a) + lgammaq(b) - lgammaq(a + b);
  }
  if (a < 1e5) {
    return lgammaq(a) + ln_gamma_drop(a, b);
  }
  return logq(2 * M_PIq / b) / 2 - (a - 0.5) * log1pq(b / a) - b * log1pq(a / b) +
         stirling_correction(a) + stirling_correction(b) - stirling_correction(a + b);
}

/* B(a, b) = 1 on a curve through (1, 1). The error next to it is absolute. */
static double ln_beta_error(double *x) {
  return ulp_error_q(rgsafemath_ln_beta_certified(x[0], x[1]), ref_ln_beta(x[0], x[1]), 0x1p-70);
}

/* I_x(a, b) B(a, b) / (x^a y^b) for x below (a + 1) / (a + b + 2), as the continued
 * fraction https://dlmf.nist.gov/8.17.E22 */
static __float128 beta_fraction(__float128 a, __float128 b, __float128 x) {
  __float128 value = 1;
  __float128 c = 1;
  __float128 d = 0;
  for (int k = 1;; ++k) {
    const int m = k / 2;
    const __float128 term = k % 2 != 0 ? -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + k))
                                       : m * (b - m) * x / ((a + k - 1) * (a + k));
    d = 1 / (1 + term * d);
    c = 1 + term / c;
    value *= c * d;
    if (fabsq(c * d - 1) < 0x1p-104) {
      return 1 / (a * value);
    }
  }
}

typedef struct {
  __float128 lower;
  __float128 upper;
  __float128 density;
} tails;

/* I_x(a, b), I_y(b, a), and x^a y^b / B(a, b) */
static tails ref_beta_tails(double a, double b, __float128 x, __float128 y) {
  const __float128 density = expq(a * logq(x) + b * logq(y) - ref_ln_beta(a, b));
  if (x * ((__float128)a + b + 2) < (__float128)a + 1) {
    const __float128 lower = density * beta_fraction(a, b, x);
    return (tails){lower, 1 - lower, density};
  }
  const __float128 upper = density * beta_fraction(b, a, y);
  return (tails){1 - upper, upper, density};
}

/* The larger error of the two tails. The third argument comes in as a distance from the mean
 * in standard deviations. For an x above 1/2 the parameters change places. */
static double beta_inc_error(double *x) {
  const double a = x[0];
  const double b = x[1];
  const double n = a + b;
  double lower;
  double upper;
  x[2] = fmin(a / n * exp(x[2] * sqrt(b / (a * (n + 1.0)))), 1.0 - 0x1p-20);
  if (x[2] > 0.5) {
    x[0] = b;
    x[1] = a;
    x[2] = 1.0 - x[2];
  }
  const tails exact = ref_beta_tails(x[0], x[1], x[2], 1 - (__float128)x[2]);
  rgsafemath_beta_inc_certified(x[0], x[1], x[2], 1.0 - x[2], &lower, &upper);
  return fmax(ulp_error_q(lower, exact.lower, 0.0), ulp_error_q(upper, exact.upper, 0.0));
}

/* The larger error of x and 1 - x. The reference is a Newton step from the result for the
 * logarithm of the odds x / (1 - x), which squares the relative error. A result of 0 needs a root
 * below half of the smallest number. */
static double beta_quantile_error(double *x) {
  double part;
  double rest;
  rgsafemath_beta_quantile_certified(x[0], x[1], x[2], 1.0 - x[2], &part, &rest);
  const __float128 small = fmaxq(fmin(part, rest), DBL_TRUE_MIN / 2.0Q);
  const __float128 u = part <= rest ? small : 1 - small;
  const __float128 v = part <= rest ? 1 - small : small;
  const tails exact = ref_beta_tails(x[0], x[1], u, v);
  const __float128 step = logq(x[2] / exact.lower) * exact.lower / exact.density;
  if (part == 0.0 || rest == 0.0) {
    return part == 0.0 && rest == 1.0 && step <= 0 || rest == 0.0 && part == 1.0 && step >= 0
               ? 0.0
               : HUGE_VAL;
  }
  const __float128 odds = u / v * expq(step);
  return fmax(ulp_error_q(part, odds / (1 + odds), 0.0), ulp_error_q(rest, 1 / (1 + odds), 0.0));
}

/* P(a, x) Gamma(a) / (x^a exp(-x)) as the series https://dlmf.nist.gov/8.7.E1 */
static __float128 gamma_series(__float128 a, __float128 x) {
  __float128 term = 1 / a;
  __float128 sum = term;
  for (int n = 1; term > 0x1p-110 * sum; ++n) {
    term *= x / (a + n);
    sum += term;
  }
  return sum;
}

/* Q(a, x) Gamma(a) / (x^a exp(-x)) for x > a + 1, as the even part of the continued fraction
 * https://dlmf.nist.gov/8.9.E2 */
static __float128 gamma_fraction(__float128 a, __float128 x) {
  __float128 b = x + 1 - a;
  __float128 d = 1 / b;
  __float128 value = d;
  __float128 c = HUGE_VAL;
  for (int n = 1;; ++n) {
    const __float128 term = n * (a - n);
    b += 2;
    d = 1 / (b + term * d);
    c = b + term / c;
    value *= c * d;
    if (fabsq(c * d - 1) < 0x1p-104) {
      return value;
    }
  }
}

/* P(a, x), Q(a, x), and x^a exp(-x) / Gamma(a) */
static tails ref_gamma_tails(double a, __float128 x) {
  const __float128 density = expq(a * logq(x) - x - lgammaq(a));
  if (x < (__float128)a + 1) {
    const __float128 lower = density * gamma_series(a, x);
    return (tails){lower, 1 - lower, density};
  }
  const __float128 upper = density * gamma_fraction(a, x);
  return (tails){1 - upper, upper, density};
}

/* The larger error of the two tails. From a = 8 on, the second argument comes in as a
 * distance from the mean in standard deviations. */
static double gamma_inc_error(double *x) {
  double lower;
  double upper;
  if (x[0] >= 8.0) {
    x[1] = x[0] * exp(x[1] / sqrt(x[0]));
  }
  const tails exact = ref_gamma_tails(x[0], x[1]);
  rgsafemath_gamma_inc_certified(x[0], x[1], &lower, &upper);
  return fmax(ulp_error_q(lower, exact.lower, 0.0), ulp_error_q(upper, exact.upper, 0.0));
}

/* P(|T| > t) as the lower tail for the arguments (nu / 2, 1/2) */
static tails ref_student_t(double t, double nu) {
  const __float128 t2 = (__float128)t * t;
  return ref_beta_tails(0.5 * nu, 0.5, nu / (nu + t2), t2 / (nu + t2));
}

/* The larger error at t and -t */
static double student_t_sf_error(double *x) {
  const __float128 tail = ref_student_t(x[0], x[1]).lower / 2;
  return fmax(ulp_error_q(rgsafemath_student_t_sf_certified(x[0], x[1]), tail, 0.0),
              ulp_error_q(rgsafemath_student_t_sf_certified(-x[0], x[1]), 1 - tail, 0.0));
}

/* The reference for a probability below 1/2 is a Newton step from the result, which squares
 * the relative error. An infinite result needs P(T > DBL_MAX) >= p. */
static double student_t_quantile_error(double *x) {
  const double t = -rgsafemath_student_t_quantile_certified(x[0], x[1]);
  const tails exact = ref_student_t(isfinite(t) ? t : DBL_MAX, x[1]);
  const __float128 excess =
      x[0] < 0.25 ? exact.lower / 2 - x[0] : (0.5 - (__float128)x[0]) - exact.upper / 2;
  if (!isfinite(t)) {
    return excess >= 0 ? 0.0 : HUGE_VAL;
  }
  return ulp_error_q(t, t + t * excess / exact.density, 0.0);
}

/* The slice holds x[0], x[0] + x[1], x[0] + x[2], and up to 37 more numbers between the last
 * two. Below 0, the result has a zero, and the error next to it is absolute. */
static double log_sum_exp_error(double *x) {
  const interval between = {fmin(x[1], x[2]), fmax(x[1], x[2])};
  const double absolute = x[0] < 0.0 ? -0x1p-62 * x[0] : 0.0;
  uint64_t state = to_bits(x[1]) ^ to_bits(x[2]);
  const int n = 3 + (int)(splitmix64(&state) % 38);
  double xs[40] = {x[0]};
  __float128 sum = 0;
  for (int i = 1; i < n; ++i) {
    xs[i] = x[0] + (i < 3 ? x[i] : draw(&state, between));
    sum += expq((__float128)xs[i] - x[0]);
  }
  return ulp_error_q(rgsafemath_log_sum_exp_certified(xs, (size_t)n), x[0] + log1pq(sum), absolute);
}

static const statistics_function FUNCTIONS[] = {
    {"ln_beta",
     2,
     ln_beta_error,
     {{{DBL_TRUE_MIN, 1.0}, {DBL_TRUE_MIN, 1.0}},
      {{0x1p-10, 1.0}, {0x1p-10, 1.0}},
      {{0x1p-10, 1.0}, {1.0, 8.0}},
      {{1.0, 8.0}, {1.0, 8.0}},
      {{0x1p-10, 8.0}, {8.0, 64.0}},
      {{8.0, 64.0}, {8.0, 64.0}},
      {{0x1p-10, 8.0}, {64.0, 0x1p80}},
      {{8.0, 0x1p80}, {8.0, 0x1p80}},
      {{0x1p-10, 8.0}, {0x1p80, DBL_MAX}},
      {{8.0, 1e305}, {8.0, 1e305}},
      {{DBL_TRUE_MIN, 0x1p-10}, {1.0, DBL_MAX}}}},
    {"beta_inc",
     3,
     beta_inc_error,
     {{{0x1p-20, 8.0}, {0x1p-20, 8.0}, {0x1p-6, 40.0}},
      {{0x1p-20, 8.0}, {0x1p-20, 8.0}, {-40.0, -0x1p-6}},
      {{0x1p-20, 8.0}, {8.0, 1024.0}, {0x1p-6, 40.0}},
      {{0x1p-20, 8.0}, {8.0, 1024.0}, {-40.0, -0x1p-6}},
      {{8.0, 16.0}, {8.0, 1024.0}, {0x1p-6, 40.0}},
      {{8.0, 16.0}, {8.0, 1024.0}, {-40.0, -0x1p-6}},
      {{16.0, 1024.0}, {16.0, 1024.0}, {0x1p-6, 40.0}},
      {{16.0, 1024.0}, {16.0, 1024.0}, {-40.0, -0x1p-6}},
      {{0x1p-20, 16.0}, {1024.0, 0x1p27}, {0x1p-6, 40.0}},
      {{0x1p-20, 16.0}, {1024.0, 0x1p27}, {-40.0, -0x1p-6}},
      {{16.0, 0x1p20}, {1024.0, 0x1p27}, {0x1p-6, 40.0}},
      {{16.0, 0x1p20}, {1024.0, 0x1p27}, {-40.0, -0x1p-6}}}},
    {"beta_quantile",
     3,
     beta_quantile_error,
     {{{0x1p-10, 1.0}, {0x1p-10, 1.0}, {0x1p-10, 0.5}},
      {{0x1p-10, 1.0}, {1.0, 8.0}, {0x1p-10, 0.5}},
      {{0x1p-10, 1.0}, {8.0, 0x1p27}, {0x1p-10, 0.5}},
      {{1.0, 8.0}, {0x1p-10, 1.0}, {0x1p-10, 0.5}},
      {{1.0, 8.0}, {0x1p-10, 1.0}, {DBL_TRUE_MIN, 0x1p-10}},
      {{1.0, 8.0}, {1.0, 8.0}, {0x1p-10, 0.5}},
      {{1.0, 8.0}, {1.0, 8.0}, {DBL_TRUE_MIN, 0x1p-10}},
      {{1.0, 8.0}, {8.0, 0x1p27}, {0x1p-10, 0.5}},
      {{1.0, 8.0}, {8.0, 0x1p27}, {DBL_TRUE_MIN, 0x1p-10}},
      {{8.0, 1024.0}, {0x1p-10, 8.0}, {0x1p-10, 0.5}},
      {{8.0, 1024.0}, {0x1p-10, 8.0}, {DBL_TRUE_MIN, 0x1p-10}},
      {{8.0, 1024.0}, {8.0, 1024.0}, {0x1p-10, 0.5}},
      {{8.0, 1024.0}, {8.0, 1024.0}, {DBL_TRUE_MIN, 0x1p-10}},
      {{8.0, 0x1p20}, {1024.0, 0x1p27}, {0x1p-10, 0.5}},
      {{8.0, 0x1p20}, {1024.0, 0x1p27}, {DBL_TRUE_MIN, 0x1p-10}},
      {{1024.0, 0x1p27}, {0x1p-10, 0x1p20}, {DBL_TRUE_MIN, 0.5}}}},
    {"gamma_inc",
     2,
     gamma_inc_error,
     {{{0x1p-20, 8.0}, {0x1p-60, 3.0}},
      {{0x1p-3, 8.0}, {0x1p-3, 3.0}},
      {{0x1p-20, 8.0}, {3.0, 745.0}},
      {{0.5, 8.0}, {3.0, 32.0}},
      {{8.0, 12.0}, {0x1p-6, 40.0}},
      {{8.0, 12.0}, {-40.0, -0x1p-6}},
      {{12.0, 1024.0}, {0x1p-6, 40.0}},
      {{12.0, 1024.0}, {-40.0, -0x1p-6}},
      {{1024.0, 0x1p27}, {0x1p-6, 40.0}},
      {{1024.0, 0x1p27}, {-40.0, -0x1p-6}}}},
    {"student_t_sf",
     2,
     student_t_sf_error,
     {{{0x1p-30, 1.0}, {0x1p-20, 1.0}},
      {{1.0, 64.0}, {0x1p-20, 1.0}},
      {{64.0, 1e300}, {0x1p-20, 1.0}},
      {{0x1p-30, 1.0}, {1.0, 8.0}},
      {{1.0, 64.0}, {1.0, 8.0}},
      {{64.0, 1e40}, {1.0, 8.0}},
      {{0x1p-30, 1.0}, {8.0, 1024.0}},
      {{1.0, 64.0}, {8.0, 1024.0}},
      {{0x1p-30, 1.0}, {1024.0, 0x1p28}},
      {{1.0, 40.0}, {1024.0, 0x1p28}}}},
    {"student_t_quantile",
     2,
     student_t_quantile_error,
     {{{DBL_TRUE_MIN, 0.25}, {0x1p-10, 1.0}},
      {{0x1p-10, 0.25}, {0x1p-10, 1.0}},
      {{0.25, 0.5}, {0x1p-20, 1.0}},
      {{DBL_TRUE_MIN, 0.25}, {1.0, 8.0}},
      {{0x1p-10, 0.25}, {1.0, 8.0}},
      {{0.25, 0.5}, {1.0, 8.0}},
      {{DBL_TRUE_MIN, 0.25}, {8.0, 1024.0}},
      {{0x1p-10, 0.25}, {8.0, 1024.0}},
      {{0.25, 0.5}, {8.0, 1024.0}},
      {{DBL_TRUE_MIN, 0.25}, {1024.0, 0x1p28}},
      {{0x1p-10, 0.25}, {1024.0, 0x1p28}},
      {{0.25, 0.5}, {1024.0, 0x1p28}}}},
    {"log_sum_exp",
     3,
     log_sum_exp_error,
     {{{0x1p-10, 1.0}, {-1.0, -0x1p-20}, {-1.0, -0x1p-20}},
      {{1.0, 64.0}, {-40.0, -0x1p-10}, {-40.0, -0x1p-10}},
      {{0x1p-60, 0x1p-10}, {-60.0, -1.0}, {-60.0, -1.0}},
      {{0x1p-600, 0x1p-60}, {-500.0, -40.0}, {-500.0, -40.0}},
      {{DBL_TRUE_MIN, 0x1p-600}, {-780.0, -400.0}, {-780.0, -400.0}},
      {{64.0, 0x1p70}, {-600.0, -0x1p-10}, {-600.0, -0x1p-10}},
      {{-64.0, -1.0}, {-10.0, -0x1p-20}, {-10.0, -0x1p-20}},
      {{-1.0, -0x1p-10}, {-40.0, -0x1p-10}, {-40.0, -0x1p-10}},
      {{-0x1p-10, -0x1p-60}, {-60.0, -1.0}, {-60.0, -1.0}},
      {{-0x1p-600, -DBL_TRUE_MIN}, {-780.0, -400.0}, {-780.0, -400.0}},
      {{-0x1p70, -64.0}, {-600.0, -0x1p-10}, {-600.0, -0x1p-10}}}},
};

static const statistics_function *find_function(const char *name) {
  for (size_t i = 0; i < sizeof FUNCTIONS / sizeof FUNCTIONS[0]; ++i) {
    if (strcmp(FUNCTIONS[i].name, name) == 0) {
      return &FUNCTIONS[i];
    }
  }
  return NULL;
}

static void sweep(const statistics_function *f, const interval box[MAX_ARGUMENTS],
                  unsigned long long n, uint64_t *state) {
  hard_case worst[KEEP] = {0};
  unsigned long long above_one = 0;
  for (unsigned long long i = 0; i < n; ++i) {
    hard_case sample = {0};
    for (int k = 0; k < f->arguments; ++k) {
      sample.x[k] = draw(state, box[k]);
    }
    sample.ulp = f->error(sample.x);
    keep_worst(worst, &sample);
    above_one += sample.ulp > 1.0;
  }
  printf("%s", f->name);
  for (int k = 0; k < f->arguments; ++k) {
    printf(" [%.17g, %.17g)", box[k].lo, box[k].hi);
  }
  printf(" N=%llu above_1_ulp=%llu\n", n, above_one);
  print_worst(worst, f->arguments);
}

int main(int argc, char **argv) {
  const statistics_function *f = argc > 2 ? find_function(argv[1]) : NULL;
  if (f == NULL || (argc > 4 && argc != 4 + 2 * f->arguments)) {
    fprintf(stderr, "usage: %s FUNCTION N [SEED [LO HI for every argument]]\nfunctions:", argv[0]);
    for (size_t i = 0; i < sizeof FUNCTIONS / sizeof FUNCTIONS[0]; ++i) {
      fprintf(stderr, " %s", FUNCTIONS[i].name);
    }
    fputc('\n', stderr);
    return 2;
  }
  const unsigned long long n = strtoull(argv[2], NULL, 10);
  uint64_t state = argc > 3 ? strtoull(argv[3], NULL, 10) : 1;
  if (argc > 4) {
    interval box[MAX_ARGUMENTS];
    for (int k = 0; k < f->arguments; ++k) {
      box[k] = (interval){strtod(argv[4 + 2 * k], NULL), strtod(argv[5 + 2 * k], NULL)};
      if (!is_one_signed(box[k])) {
        fprintf(stderr, "need LO < HI on the same side of 0\n");
        return 2;
      }
    }
    sweep(f, box, n, &state);
    return 0;
  }
  for (int i = 0; i < MAX_BOXES && f->boxes[i][0].lo < f->boxes[i][0].hi; ++i) {
    sweep(f, f->boxes[i], n, &state);
  }
  return 0;
}

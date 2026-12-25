/*
 * Times two builds of librgsafemath against each other through the C ABI and counts
 * the results that differ.
 *
 *   cc -O2 -o bench_compare bench_compare.c -ldl -lm
 *   bench_compare OLD.so NEW.so scalars
 *   bench_compare OLD.so NEW.so slices
 *   bench_compare OLD.so NEW.so distributions
 *   bench_compare OLD.so NEW.so products [PAUSE] < benchmarks/product_tiles.txt
 *   bench_compare OLD.so NEW.so first < benchmarks/product_tiles.txt
 *
 * Rounds alternate the two libraries and swap which one goes first. A row gives the median
 * time of each library over the rounds, the ratio of the medians, the ratio of the smallest
 * times, the number of rounds, and how many of the outputs differ. Pin the process to one
 * core and set RAYON_NUM_THREADS for figures that can be compared.
 *
 * With several threads, give a PAUSE of 100 microseconds or more before each sample. The
 * threads that one library has started look for more work before they go to sleep, and
 * without a pause they do so while the other library is timed.
 *
 * The parameters in a row of the table "distributions" are uniform on a logarithmic scale
 * between the limits. The argument lies within four standard deviations of the mean.
 *
 * A line of the tile list reads "m k n spread density kind". Entries are uniform on (-1, 1)
 * and scaled by 2^-e with e uniform below the spread; the density is the share of nonzero
 * entries. The kind is "full" for entries of 53 bits, "mixed" for a B of 24 bits, "rows"
 * for an A whose rows lie up to 200 binary orders apart. Lines that start with # are skipped.
 *
 * The table "products" has a row for the automatic backend, for each of the two exact
 * engines and for C - A B. The automatic backend learns from the products of its process, and
 * here those are all tiles so far. In the table "first" every tile gets a process of its own,
 * and a row gives the mean time over the first products that each library sees there.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum { N = 1024, MAX_ROUNDS = 1001, MIN_ROUNDS = 7 };

typedef double (*fn1)(double);
typedef double (*fn2)(double, double);
typedef double (*fn_sum)(const double *, size_t);
typedef double (*fn_dot)(const double *, const double *, size_t);
typedef int32_t (*fn_slice)(const double *, double *, size_t);
typedef void (*fn_pair)(double, double *, double *);
typedef void (*fn_pair_slice)(const double *, size_t, double *, double *);
typedef int32_t (*fn_gemm)(const double *, const double *, size_t, size_t, size_t, uint32_t,
                           double *);
typedef int32_t (*fn_residual)(const double *, const double *, const double *, size_t, size_t,
                               size_t, double *);

static void *libs[2];

static void open_libraries(char **paths) {
  for (int lib = 0; lib < 2; ++lib) {
    libs[lib] = dlopen(paths[lib], RTLD_NOW | RTLD_LOCAL);
    if (!libs[lib]) {
      fprintf(stderr, "%s\n", dlerror());
      exit(1);
    }
  }
}

static uint64_t state = 0x9e3779b97f4a7c15ULL;

static double uniform(void) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return (double)(state >> 11) * 0x1p-53;
}

static double within(double lo, double hi) { return lo + (hi - lo) * uniform(); }

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static void *symbol(int lib, const char *name) {
  char full[96];
  snprintf(full, sizeof full, "rgsafemath_%s", name);
  return dlsym(libs[lib], full);
}

static void *allocate(size_t len) {
  void *p = malloc((len ? len : 1) * sizeof(double));
  if (!p) {
    fprintf(stderr, "out of memory\n");
    exit(1);
  }
  return p;
}

static size_t count_different(const double *a, const double *b, size_t len) {
  size_t count = 0;
  for (size_t i = 0; i < len; ++i) count += memcmp(&a[i], &b[i], sizeof *a) != 0;
  return count;
}

static int by_size(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Nanoseconds between two samples. */
static double pause_ns;

static void wait_for_sleep(void) {
  const double end = now() + pause_ns;
  while (pause_ns > 0 && now() < end) {
  }
}

/* One call of a kernel. `state` is the operand set, `lib` selects library and output. */
typedef void (*call)(const void *state, int lib);

struct timing {
  double median[2], best[2];
  int rounds;
};

/*
 * Nanoseconds per call. One sample repeats the call until it takes 5 microseconds, so the
 * clock costs at most half a percent. The rounds share a budget of 0.3 seconds.
 */
static struct timing measure(call run, const void *operands) {
  static double sample[2][MAX_ROUNDS];
  struct timing t = {{0, 0}, {0, 0}, 0};
  double slowest = 0;
  int repeat = 1;
  /* The first call may start threads and touch new pages. */
  for (int lib = 0; lib < 2; ++lib) run(operands, lib);
  for (;;) {
    for (int lib = 0; lib < 2; ++lib) {
      const double begin = now();
      for (int i = 0; i < repeat; ++i) run(operands, lib);
      slowest = fmax(lib ? slowest : 0, now() - begin);
    }
    if (slowest > 5e3 || repeat > 1 << 20) break;
    repeat *= 2;
  }
  t.rounds = (int)fmin(MAX_ROUNDS, fmax(MIN_ROUNDS, 0.15e9 / (slowest + pause_ns))) | 1;
  for (int r = 0; r < t.rounds; ++r)
    for (int turn = 0; turn < 2; ++turn) {
      const int lib = (r + turn) & 1;
      wait_for_sleep();
      const double begin = now();
      for (int i = 0; i < repeat; ++i) run(operands, lib);
      sample[lib][r] = (now() - begin) / repeat;
    }
  for (int lib = 0; lib < 2; ++lib) {
    qsort(sample[lib], (size_t)t.rounds, sizeof(double), by_size);
    t.median[lib] = sample[lib][t.rounds / 2];
    t.best[lib] = sample[lib][0];
  }
  return t;
}

/* `count` operations per call. */
static void print_times(struct timing t, double count) {
  printf("\t%.4g\t%.4g\t%.3f\t%.3f\t%d", t.median[0] / count, t.median[1] / count,
         t.median[0] / t.median[1], t.best[0] / t.best[1], t.rounds);
}

/* Functions of numbers. */

struct numbers {
  void *f[2];
  double x[N], y[N];
  double *out[2], *out2[2];
};

static volatile double sink;

static void call_scalar(const void *p, int lib) {
  const struct numbers *s = p;
  const fn1 f = (fn1)s->f[lib];
  double sum = 0;
  for (int i = 0; i < N; ++i) sum += f(s->x[i]);
  sink = sum;
}

static void call_scalar2(const void *p, int lib) {
  const struct numbers *s = p;
  const fn2 f = (fn2)s->f[lib];
  double sum = 0;
  for (int i = 0; i < N; ++i) sum += f(s->x[i], s->y[i]);
  sink = sum;
}

static void call_pair(const void *p, int lib) {
  const struct numbers *s = p;
  const fn_pair f = (fn_pair)s->f[lib];
  double sum = 0, a, b;
  for (int i = 0; i < N; ++i) {
    f(s->x[i], &a, &b);
    sum += a + b;
  }
  sink = sum;
}

static void call_slice(const void *p, int lib) {
  const struct numbers *s = p;
  ((fn_slice)s->f[lib])(s->x, s->out[lib], N);
}

static void call_pair_slice(const void *p, int lib) {
  const struct numbers *s = p;
  ((fn_pair_slice)s->f[lib])(s->x, N, s->out[lib], s->out2[lib]);
}

static void call_sum(const void *p, int lib) {
  const struct numbers *s = p;
  sink = ((fn_sum)s->f[lib])(s->x, N);
}

static void call_dot(const void *p, int lib) {
  const struct numbers *s = p;
  sink = ((fn_dot)s->f[lib])(s->x, s->y, N);
}

enum shape { SCALAR, SCALAR2, PAIR, SLICE, PAIR_SLICE, SUM, DOT };

struct function {
  const char *name;
  enum shape shape;
  double lo, hi;
  int logarithmic;
};

static void fill(double *x, const struct function *f) {
  for (int i = 0; i < N; ++i)
    x[i] = f->logarithmic ? exp(within(log(f->lo), log(f->hi))) : within(f->lo, f->hi);
}

static void compare(struct numbers *s, const struct function *f, size_t *different,
                    size_t *total) {
  *different = 0;
  *total = 0;
  for (int block = 0; block < 200; ++block) {
    fill(s->x, f);
    fill(s->y, f);
    size_t count = N;
    for (int lib = 0; lib < 2; ++lib) switch (f->shape) {
        case SCALAR:
          for (int i = 0; i < N; ++i) s->out[lib][i] = ((fn1)s->f[lib])(s->x[i]);
          break;
        case SCALAR2:
          for (int i = 0; i < N; ++i) s->out[lib][i] = ((fn2)s->f[lib])(s->x[i], s->y[i]);
          break;
        case PAIR:
          for (int i = 0; i < N; ++i)
            ((fn_pair)s->f[lib])(s->x[i], &s->out[lib][i], &s->out2[lib][i]);
          break;
        case SLICE: call_slice(s, lib); break;
        case PAIR_SLICE: call_pair_slice(s, lib); break;
        case SUM:
          s->out[lib][0] = ((fn_sum)s->f[lib])(s->x, N);
          count = 1;
          break;
        case DOT:
          s->out[lib][0] = ((fn_dot)s->f[lib])(s->x, s->y, N);
          count = 1;
          break;
      }
    *different += count_different(s->out[0], s->out[1], count);
    *total += count;
    if (f->shape == PAIR || f->shape == PAIR_SLICE) {
      *different += count_different(s->out2[0], s->out2[1], count);
      *total += count;
    }
  }
}

static void functions(const struct function *list, size_t len) {
  static const call calls[] = {call_scalar,     call_scalar2, call_pair, call_slice,
                               call_pair_slice, call_sum,     call_dot};
  static struct numbers s;
  for (int lib = 0; lib < 2; ++lib) {
    s.out[lib] = allocate(N);
    s.out2[lib] = allocate(N);
  }
  puts("function\tlow\thigh\told_ns\tnew_ns\tratio\tbest_ratio\trounds\tdifferent\toutputs");
  for (size_t i = 0; i < len; ++i) {
    const struct function *f = &list[i];
    for (int lib = 0; lib < 2; ++lib) s.f[lib] = symbol(lib, f->name);
    if (!s.f[0] || !s.f[1]) {
      printf("# %s is missing in the %s library\n", f->name, s.f[0] ? "new" : "old");
      continue;
    }
    fill(s.x, f);
    fill(s.y, f);
    const struct timing t = measure(calls[f->shape], &s);
    size_t different, total;
    compare(&s, f, &different, &total);
    printf("%s\t%g\t%g", f->name, f->lo, f->hi);
    print_times(t, N);
    printf("\t%zu\t%zu\n", different, total);
    fflush(stdout);
  }
  for (int lib = 0; lib < 2; ++lib) {
    free(s.out[lib]);
    free(s.out2[lib]);
  }
}

static const struct function scalars[] = {
    {"ln_certified", SCALAR, 1e-6, 1e6, 1},
    {"ln1p_certified", SCALAR, -0.9, 4, 0},
    {"log1mexp", SCALAR, 1e-3, 30, 1},
    {"log_sinh_positive", SCALAR, 1e-3, 30, 1},
    {"log_add_exp_certified", SCALAR2, -20, 20, 0},
    {"exp_certified", SCALAR, -30, 30, 0},
    {"expm1_certified", SCALAR, -4, 4, 0},
    {"atan_certified", SCALAR, -10, 10, 0},
    {"half_minus_atan_over_pi", SCALAR, -10, 10, 0},
    {"erf_certified", SCALAR, -3, 3, 0},
    {"erfc_certified", SCALAR, -2, 10, 0},
    {"erfcx_certified", SCALAR, 0, 20, 0},
    {"erfcx_deriv_certified", SCALAR, 0, 20, 0},
    {"lambert_w0_certified", SCALAR, 1e-3, 1e3, 1},
    {"lambert_wm1_certified", SCALAR, -0.36, -1e-6, 0},
    {"phi1_certified", SCALAR, -4, 4, 0},
    {"phi2_certified", SCALAR, -4, 4, 0},
    {"sinpi_certified", SCALAR, -4, 4, 0},
    {"cospi_certified", SCALAR, -4, 4, 0},
    {"sinhc_pair", PAIR, -4, 4, 0},
    {"ln_gamma_certified", SCALAR, 0.1, 8, 1},
    {"ln_gamma_certified", SCALAR, 8, 1e9, 1},
    {"normal_sf_certified", SCALAR, -4, 4, 0},
    {"normal_sf_certified", SCALAR, 4, 38, 0},
    {"normal_pdf_certified", SCALAR, -4, 4, 0},
    {"normal_quantile_certified", SCALAR, 0, 1, 0},
    {"normal_isf_certified", SCALAR, 1e-300, 0.1, 1},
};

static const struct function slices[] = {
    {"exp_slice", SLICE, -30, 30, 0},
    {"exp_slice", SLICE, -760, 30, 0},
    {"erfcx_slice", SLICE, 0, 20, 0},
    {"erfcx_slice", SLICE, -26, 30, 0},
    {"erfcx_deriv_certified_slice", SLICE, 0, 20, 0},
    {"erfcx_deriv_certified_slice", SLICE, -26, 30, 0},
    {"phi1_slice", SLICE, -0.5, 0.5, 0},
    {"phi1_slice", SLICE, -4, 4, 0},
    {"phi2_slice", SLICE, -0.5, 0.5, 0},
    {"phi2_slice", SLICE, -4, 4, 0},
    {"sinpi_slice", SLICE, -4, 4, 0},
    {"cospi_slice", SLICE, -4, 4, 0},
    {"sincospi_slice", PAIR_SLICE, -4, 4, 0},
    {"log_sum_exp_certified", SUM, -20, 20, 0},
    {"sum2", SUM, -1, 1, 0},
    {"dot2", DOT, -1, 1, 0},
    {"repro_sum", SUM, -1, 1, 0},
    {"repro_dot", DOT, -1, 1, 0},
    {"blue_norm2", SUM, -1, 1, 0},
};

/* Functions of probability distributions. */

typedef void (*fn_gamma)(double, double, double *, double *);
typedef void (*fn_beta)(double, double, double, double, double *, double *);

enum family { LN_BETA, GAMMA, BETA, BETA_QUANTILE, STUDENT_T, STUDENT_T_QUANTILE };

struct distribution {
  const char *name;
  enum family family;
  double a[2], b[2]; /* limits of the parameters */
};

struct arguments {
  void *f[2];
  enum family family;
  double v[4][N];
  double *out[2][2];
};

static int has_two_results(enum family f) {
  return f == GAMMA || f == BETA || f == BETA_QUANTILE;
}

static void call_distribution(const void *p, int lib) {
  const struct arguments *s = p;
  const double(*v)[N] = s->v;
  double *first = s->out[lib][0], *second = s->out[lib][1];
  if (s->family == GAMMA) {
    const fn_gamma f = (fn_gamma)s->f[lib];
    for (int i = 0; i < N; ++i) f(v[0][i], v[1][i], &first[i], &second[i]);
  } else if (has_two_results(s->family)) {
    const fn_beta f = (fn_beta)s->f[lib];
    for (int i = 0; i < N; ++i) f(v[0][i], v[1][i], v[2][i], v[3][i], &first[i], &second[i]);
  } else {
    const fn2 f = (fn2)s->f[lib];
    for (int i = 0; i < N; ++i) first[i] = f(v[0][i], v[1][i]);
  }
}

static double parameter(const double limits[2]) {
  return exp(within(log(limits[0]), log(limits[1])));
}

static void draw(struct arguments *s, const struct distribution *d) {
  for (int i = 0; i < N; ++i) {
    const double a = parameter(d->a), z = within(-4, 4);
    /* The probabilities below and above z standard deviations */
    const double p = erfc(-z * M_SQRT1_2) / 2, q = erfc(z * M_SQRT1_2) / 2;
    double v[4] = {a, 0, 0, 0};
    switch (d->family) {
      case GAMMA: v[1] = (a + 0.5) * exp(z / sqrt(a + 1)); break;
      case STUDENT_T: v[0] = z, v[1] = a; break;
      case STUDENT_T_QUANTILE: v[0] = p, v[1] = a; break;
      case LN_BETA: v[1] = parameter(d->b); break;
      case BETA_QUANTILE: v[1] = parameter(d->b), v[2] = p, v[3] = q; break;
      case BETA: {
        const double b = parameter(d->b);
        const double odds =
            (a + 0.5) / (b + 0.5) * exp(z * sqrt(1 / (a + 1) + 1 / (b + 1)));
        v[1] = b, v[2] = odds / (1 + odds), v[3] = 1 / (1 + odds);
        break;
      }
    }
    for (int j = 0; j < 4; ++j) s->v[j][i] = v[j];
  }
}

static const struct distribution distributions[] = {
    {"ln_beta_certified", LN_BETA, {0.1, 8}, {0.1, 8}},
    {"ln_beta_certified", LN_BETA, {0.1, 8}, {8, 1e6}},
    {"ln_beta_certified", LN_BETA, {8, 1e6}, {8, 1e6}},
    {"gamma_inc_certified", GAMMA, {0.1, 3}, {1, 1}},
    {"gamma_inc_certified", GAMMA, {3, 100}, {1, 1}},
    {"gamma_inc_certified", GAMMA, {100, 1e9}, {1, 1}},
    {"beta_inc_certified", BETA, {0.1, 3}, {0.1, 3}},
    {"beta_inc_certified", BETA, {0.1, 3}, {3, 1e4}},
    {"beta_inc_certified", BETA, {3, 100}, {3, 100}},
    {"beta_inc_certified", BETA, {100, 1e9}, {100, 1e9}},
    {"beta_quantile_certified", BETA_QUANTILE, {0.1, 3}, {0.1, 3}},
    {"beta_quantile_certified", BETA_QUANTILE, {0.1, 3}, {3, 1e4}},
    {"beta_quantile_certified", BETA_QUANTILE, {3, 100}, {3, 100}},
    {"beta_quantile_certified", BETA_QUANTILE, {100, 1e9}, {100, 1e9}},
    {"student_t_sf_certified", STUDENT_T, {1, 5}, {1, 1}},
    {"student_t_sf_certified", STUDENT_T, {5, 100}, {1, 1}},
    {"student_t_sf_certified", STUDENT_T, {100, 1e6}, {1, 1}},
    {"student_t_quantile_certified", STUDENT_T_QUANTILE, {1, 5}, {1, 1}},
    {"student_t_quantile_certified", STUDENT_T_QUANTILE, {5, 100}, {1, 1}},
    {"student_t_quantile_certified", STUDENT_T_QUANTILE, {100, 1e6}, {1, 1}},
};

static void time_distributions(void) {
  static struct arguments s;
  for (int i = 0; i < 4; ++i) s.out[i / 2][i % 2] = allocate(N);
  puts("function\ta_low\ta_high\tb_low\tb_high\told_ns\tnew_ns\tratio\tbest_ratio\trounds\t"
       "different\toutputs");
  for (size_t i = 0; i < sizeof distributions / sizeof *distributions; ++i) {
    const struct distribution *d = &distributions[i];
    s.family = d->family;
    for (int lib = 0; lib < 2; ++lib) s.f[lib] = symbol(lib, d->name);
    draw(&s, d);
    const struct timing t = measure(call_distribution, &s);
    size_t different = 0, total = 0;
    for (int block = 0; block < 200; ++block) {
      draw(&s, d);
      for (int lib = 0; lib < 2; ++lib) call_distribution(&s, lib);
      for (int k = 0; k <= has_two_results(d->family); ++k) {
        different += count_different(s.out[0][k], s.out[1][k], N);
        total += N;
      }
    }
    printf("%s\t%g\t%g\t%g\t%g", d->name, d->a[0], d->a[1], d->b[0], d->b[1]);
    print_times(t, N);
    printf("\t%zu\t%zu\n", different, total);
    fflush(stdout);
  }
  for (int i = 0; i < 4; ++i) free(s.out[i / 2][i % 2]);
}

/* Exact matrix products. */

struct product {
  void *f[2];
  size_t m, k, n;
  uint32_t backend;
  const double *a, *b, *c;
  double *out[2];
};

static void call_gemm(const void *p, int lib) {
  const struct product *s = p;
  ((fn_gemm)s->f[lib])(s->a, s->b, s->m, s->k, s->n, s->backend, s->out[lib]);
}

static void call_residual(const void *p, int lib) {
  const struct product *s = p;
  ((fn_residual)s->f[lib])(s->a, s->b, s->c, s->m, s->k, s->n, s->out[lib]);
}

static double *entries(size_t len, int spread, double density) {
  double *p = allocate(len);
  for (size_t i = 0; i < len; ++i) p[i] = ldexp(within(-1, 1), -(int)(spread * uniform()));
  if (density < 1)
    for (size_t i = 0; i < len; ++i)
      if (uniform() >= density) p[i] = 0;
  return p;
}

/* Exponents of the lowest and of the leading bit of a nonzero number. */
static void bit_range(double v, int *low, int *high) {
  int e;
  const uint64_t digits = (uint64_t)ldexp(fabs(frexp(v, &e)), 53);
  *high = e;
  *low = e - 53 + __builtin_ctzll(digits);
}

struct counts {
  double active, live; /* nonzero entries of A, products of two nonzero entries */
  int bits;            /* from the lowest bit of a product to the leading one */
};

static struct counts count(const double *a, const double *b, size_t m, size_t k, size_t n) {
  struct counts c = {0, 0, 0};
  int base = 1 << 20, top = -(1 << 20);
  for (size_t t = 0; t < k; ++t) {
    int low[2] = {1 << 20, 1 << 20}, high[2] = {-(1 << 20), -(1 << 20)}, l, h;
    double nonzero[2] = {0, 0};
    for (int side = 0; side < 2; ++side)
      for (size_t i = 0; i < (side ? n : m); ++i) {
        const double v = side ? b[t * n + i] : a[i * k + t];
        if (v == 0) continue;
        bit_range(v, &l, &h);
        if (l < low[side]) low[side] = l;
        if (h > high[side]) high[side] = h;
        nonzero[side] += 1;
      }
    c.active += nonzero[0];
    c.live += nonzero[0] * nonzero[1];
    if (nonzero[0] > 0 && nonzero[1] > 0) {
      if (low[0] + low[1] < base) base = low[0] + low[1];
      if (high[0] + high[1] > top) top = high[0] + high[1];
    }
  }
  c.bits = top > base ? top - base : 0;
  return c;
}

struct tile {
  size_t m, k, n;
  int spread;
  double density;
  char kind[16];
  struct counts counted;
  double *a, *b, *c;
};

/* Operands for a line of the tile list. */
static struct tile make_tile(const char *line) {
  struct tile t;
  if (sscanf(line, "%zu %zu %zu %d %lf %15s", &t.m, &t.k, &t.n, &t.spread, &t.density,
             t.kind) != 6) {
    fprintf(stderr, "cannot read: %s", line);
    exit(1);
  }
  t.a = entries(t.m * t.k, t.spread, t.density);
  t.b = entries(t.k * t.n, t.spread, t.density);
  t.c = entries(t.m * t.n, t.spread, 1);
  if (!strcmp(t.kind, "mixed"))
    for (size_t i = 0; i < t.k * t.n; ++i) t.b[i] = ldexp(rint(ldexp(t.b[i], 23)), -23);
  if (!strcmp(t.kind, "rows"))
    for (size_t i = 0; i < t.m; ++i) {
      const int shift = -(int)(200 * uniform());
      for (size_t j = 0; j < t.k; ++j) t.a[i * t.k + j] = ldexp(t.a[i * t.k + j], shift);
    }
  t.counted = count(t.a, t.b, t.m, t.k, t.n);
  return t;
}

static void print_tile(const struct tile *t) {
  printf("%zu\t%zu\t%zu\t%d\t%g\t%s\t%d\t%.0f\t%.0f", t->m, t->k, t->n, t->spread, t->density,
         t->kind, t->counted.bits, t->counted.active, t->counted.live);
}

static int is_tile(const char *line) { return line[0] != '#' && line[0] != '\n'; }

static void products(FILE *tiles) {
  static const struct {
    const char *symbol, *label;
    call run;
    uint32_t backend;
  } kernels[] = {
      {"exact_gemm", "auto", call_gemm, 0},
      {"exact_gemm", "limbs", call_gemm, 1},
      {"exact_gemm", "sparse", call_gemm, 4},
      {"gemm_exact_residual", "residual", call_residual, 0},
  };
  char line[256];
  puts("kernel\tm\tk\tn\tspread\tdensity\tkind\tbits\tactive\tlive\told_us\tnew_us\tratio\t"
       "best_ratio\trounds\tdifferent\toutputs");
  while (fgets(line, sizeof line, tiles)) {
    if (!is_tile(line)) continue;
    const struct tile tile = make_tile(line);
    const size_t outputs = tile.m * tile.n;
    struct product s = {{0, 0}, tile.m, tile.k, tile.n, 0, tile.a, tile.b, tile.c,
                        {allocate(outputs), allocate(outputs)}};
    for (size_t i = 0; i < sizeof kernels / sizeof *kernels; ++i) {
      for (int lib = 0; lib < 2; ++lib) s.f[lib] = symbol(lib, kernels[i].symbol);
      s.backend = kernels[i].backend;
      const struct timing t = measure(kernels[i].run, &s);
      printf("%s\t", kernels[i].label);
      print_tile(&tile);
      print_times(t, 1e3);
      printf("\t%zu\t%zu\n", count_different(s.out[0], s.out[1], outputs), outputs);
      fflush(stdout);
    }
    free(tile.a), free(tile.b), free(tile.c), free(s.out[0]), free(s.out[1]);
  }
}

/* Mean time of the automatic backend over the first products of this process. */
static void first_calls(const char *line) {
  const struct tile tile = make_tile(line);
  const size_t outputs = tile.m * tile.n;
  struct product s = {{symbol(0, "exact_gemm"), symbol(1, "exact_gemm")},
                      tile.m, tile.k, tile.n, 0, tile.a, tile.b, tile.c,
                      {allocate(outputs), allocate(outputs)}};
  const int calls = (int)fmax(5, fmin(300, 4e7 / (double)(tile.m * tile.k * tile.n)));
  double total[2] = {0, 0};
  for (int r = 0; r < calls; ++r)
    for (int turn = 0; turn < 2; ++turn) {
      const int lib = (r + turn) & 1;
      const double begin = now();
      call_gemm(&s, lib);
      total[lib] += now() - begin;
    }
  print_tile(&tile);
  printf("\t%.4g\t%.4g\t%.3f\t%d\t%zu\t%zu\n", total[0] / calls / 1e3, total[1] / calls / 1e3,
         total[0] / total[1], calls, count_different(s.out[0], s.out[1], outputs), outputs);
}

static int first_products(FILE *tiles, char **paths) {
  char line[256];
  puts("m\tk\tn\tspread\tdensity\tkind\tbits\tactive\tlive\told_us\tnew_us\tratio\tcalls\t"
       "different\toutputs");
  while (fgets(line, sizeof line, tiles)) {
    if (!is_tile(line)) continue;
    fflush(stdout);
    const pid_t child = fork();
    if (child == 0) {
      open_libraries(paths);
      first_calls(line);
      fflush(stdout);
      /* Unlike exit, this leaves the position in the tile list alone. */
      _exit(0);
    }
    int status;
    if (child < 0 || waitpid(child, &status, 0) != child || status != 0) {
      fprintf(stderr, "failed: %s", line);
      return 1;
    }
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc != 4 && argc != 5) {
    fprintf(stderr,
            "usage: %s OLD.so NEW.so scalars|slices|distributions|products|first [PAUSE]\n",
            argv[0]);
    return 2;
  }
  if (argc == 5) pause_ns = 1e3 * atof(argv[4]);
  if (!strcmp(argv[3], "first")) return first_products(stdin, argv + 1);
  open_libraries(argv + 1);
  if (!strcmp(argv[3], "scalars"))
    functions(scalars, sizeof scalars / sizeof *scalars);
  else if (!strcmp(argv[3], "slices"))
    functions(slices, sizeof slices / sizeof *slices);
  else if (!strcmp(argv[3], "distributions"))
    time_distributions();
  else if (!strcmp(argv[3], "products"))
    products(stdin);
  else {
    fprintf(stderr, "unknown table: %s\n", argv[3]);
    return 2;
  }
  return 0;
}

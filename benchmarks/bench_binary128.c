/*
 * Times the binary128 functions of two builds of librgsafemath against each other through the C
 * ABI and counts the results that differ.
 *
 *   cc -O2 -o bench_binary128 bench_binary128.c -ldl
 *   bench_binary128 OLD.so NEW.so [WORD...]
 *
 * Rounds alternate the two libraries and swap which one goes first. A row gives the median time
 * of one element or one product in nanoseconds for each library, the ratio of the medians, the
 * ratio of the smallest times, and how many of the outputs differ. Only rows whose name contains
 * all of the given words are measured. Pin the process to one core for rows with one thread.
 *
 * The first word of a name is the function, the second one the accumulator or the rounding, and
 * the third one the tier. Then the kind of the operands follows: "unit" are numbers in [1, 2),
 * "near" and "wide" have both signs and up to 16 and 200 different exponents, half of the
 * numbers of "zeros" are zero, "double" has 53 bits, and "tiny" are subnormal numbers. The last
 * words are the size and the number of threads.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_ROUNDS = 301, MIN_ROUNDS = 7, LONGEST = 100000 };

typedef struct {
  uint64_t lo, hi;
} number;

typedef struct {
  uint32_t arith, accumulate, block, threads, tier, prefetch, streaming, share;
} options;

typedef int32_t (*fn1)(const number *, number *);
typedef int32_t (*fn2)(const number *, const number *, number *);
typedef int32_t (*fn3)(const number *, const number *, const number *, number *);
typedef int32_t (*fn_slice1)(const number *, number *, size_t, const options *);
typedef int32_t (*fn_slice2)(const number *, const number *, number *, size_t, const options *);
typedef int32_t (*fn_slice3)(const number *, const number *, const number *, number *, size_t,
                             const options *);
typedef int32_t (*fn_sum)(const number *, size_t, const options *, number *);
typedef int32_t (*fn_dot)(const number *, const number *, size_t, const options *, number *);
typedef int32_t (*fn_gemv)(const number *, size_t, size_t, const number *, number *,
                           const options *);
typedef int32_t (*fn_gemm)(const number *, const number *, number *, size_t, size_t, size_t,
                           const options *);

static void *libs[2];
static char **words;

static uint64_t state = 0x9e3779b97f4a7c15ULL;

static uint64_t next(void) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state * 0x2545f4914f6cdd1dULL;
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static const char *const kinds[] = {"unit", "near", "wide", "zeros", "double", "tiny"};

static number random_number(int kind) {
  const uint64_t one = 0x3fff;
  number x = {next(), next() >> 16};
  uint64_t field = one, sign = next() >> 63 << 63;
  switch (kind) {
    case 0: sign = 0; break;
    case 1: field = one - 8 + next() % 16; break;
    case 2: field = one - 100 + next() % 200; break;
    case 3:
      field = one - 8 + next() % 16;
      if (next() >> 63) return (number){0, 0};
      break;
    case 4:
      field = one - 8 + next() % 16;
      x.lo &= ~0ULL << 60;
      break;
    default: field = 0; break;
  }
  x.hi |= field << 48 | sign;
  return x;
}

static number *numbers(size_t count, int kind) {
  number *x = aligned_alloc(64, (count * sizeof *x + 63) / 64 * 64 + 64);
  if (!x) {
    fprintf(stderr, "out of memory\n");
    exit(1);
  }
  for (size_t i = 0; i < count; ++i) x[i] = random_number(kind);
  return x;
}

struct job {
  char name[96];
  /* The function in both libraries, and how to call it: the number of operands for a loop over
     single numbers, 10 more for a slice, or one of the letters below. */
  void *f[2];
  int shape;
  options opts;
  size_t m, n, k;
  const number *a, *b, *c;
  number *out[2];
  /* Elements of the output, and what one call is divided by. */
  size_t results;
  double steps;
};

static void run(const struct job *j, int lib) {
  void *f = j->f[lib];
  const number *a = j->a, *b = j->b, *c = j->c;
  number *out = j->out[lib];
  const size_t n = j->n;
  const options *o = &j->opts;
  switch (j->shape) {
    case 1:
      for (size_t i = 0; i < n; ++i) ((fn1)f)(&a[i], &out[i]);
      break;
    case 2:
      for (size_t i = 0; i < n; ++i) ((fn2)f)(&a[i], &b[i], &out[i]);
      break;
    case 3:
      for (size_t i = 0; i < n; ++i) ((fn3)f)(&a[i], &b[i], &c[i], &out[i]);
      break;
    case 11: ((fn_slice1)f)(a, out, n, o); break;
    case 12: ((fn_slice2)f)(a, b, out, n, o); break;
    case 13: ((fn_slice3)f)(a, b, c, out, n, o); break;
    case 's': ((fn_sum)f)(a, n, o, out); break;
    case 'd': ((fn_dot)f)(a, b, n, o, out); break;
    case 'v': ((fn_gemv)f)(a, j->m, n, b, out, o); break;
    default: ((fn_gemm)f)(a, b, out, j->m, n, j->k, o); break;
  }
}

static int by_size(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* One sample repeats the call until it takes 10 microseconds. The rounds share 0.2 seconds. */
static void measure(const struct job *j) {
  static double sample[2][MAX_ROUNDS];
  double slowest = 0;
  int repeat = 1, rounds;
  for (int lib = 0; lib < 2; ++lib) run(j, lib);
  for (;;) {
    slowest = 0;
    double fastest = 1e300;
    for (int lib = 0; lib < 2; ++lib) {
      const double begin = now();
      for (int i = 0; i < repeat; ++i) run(j, lib);
      const double time = now() - begin;
      if (time > slowest) slowest = time;
      if (time < fastest) fastest = time;
    }
    if (fastest >= 1e4 || repeat >= 1 << 20) break;
    repeat *= 2;
  }
  rounds = (int)(1e8 / slowest);
  if (rounds > MAX_ROUNDS) rounds = MAX_ROUNDS;
  if (rounds < MIN_ROUNDS) rounds = MIN_ROUNDS;
  for (int round = 0; round < rounds; ++round) {
    for (int turn = 0; turn < 2; ++turn) {
      const int lib = (round + turn) % 2;
      const double begin = now();
      for (int i = 0; i < repeat; ++i) run(j, lib);
      sample[lib][round] = (now() - begin) / repeat / j->steps;
    }
  }
  double median[2], best[2];
  for (int lib = 0; lib < 2; ++lib) {
    qsort(sample[lib], (size_t)rounds, sizeof(double), by_size);
    median[lib] = sample[lib][rounds / 2];
    best[lib] = sample[lib][0];
  }
  size_t different = 0;
  for (size_t i = 0; i < j->results; ++i)
    different += memcmp(&j->out[0][i], &j->out[1][i], sizeof(number)) != 0;
  printf("%-44s %9.3f %9.3f %7.2f %7.2f %4d %zu\n", j->name, median[0], median[1],
         median[0] / median[1], best[0] / best[1], rounds, different);
  fflush(stdout);
}

static int wanted(const char *name) {
  for (char **word = words; *word; ++word)
    if (!strstr(name, *word)) return 0;
  return 1;
}

/* Looks the function up and measures the row if it is wanted. */
static void row(struct job *j, const char *function, const char *mode, const char *tier,
                int kind, const char *size) {
  char full[96];
  snprintf(j->name, sizeof j->name, "%s %s %s %s %s t%u", function, mode, tier, kinds[kind],
           size, j->opts.threads);
  if (!wanted(j->name)) return;
  const char *kernel = strchr(function, '.') ? strchr(function, '.') + 1 : function;
  const int slice = strncmp(function, "slice.", 6) == 0;
  snprintf(full, sizeof full, "rgsafemath_binary128_%s%s", kernel, slice ? "_slice" : "");
  for (int lib = 0; lib < 2; ++lib) {
    j->f[lib] = dlsym(libs[lib], full);
    if (!j->f[lib]) return;
  }
  const size_t inputs = j->a == NULL;
  const size_t count_a = j->shape == 'v' ? j->m * j->n : j->shape == 'm' ? j->m * j->k : j->n;
  const size_t count_b = j->shape == 'm' ? j->k * j->n : j->n;
  number *a = NULL, *b = NULL, *c = NULL;
  if (inputs) {
    j->a = a = numbers(count_a, kind);
    j->b = b = numbers(count_b, kind);
    j->c = c = numbers(count_b, kind);
    if (strstr(function, "sqrt"))
      for (size_t i = 0; i < count_a; ++i) a[i].hi &= ~0ULL >> 1;
  }
  for (int lib = 0; lib < 2; ++lib) j->out[lib] = numbers(j->results, 0);
  measure(j);
  for (int lib = 0; lib < 2; ++lib) free(j->out[lib]);
  free(a);
  free(b);
  free(c);
  j->a = j->b = j->c = NULL;
}

static const char *const tiers[] = {"auto", "scalar", "sse2", "avx2", "avx512"};

static const struct {
  const char *name;
  int operands;
} operations[] = {{"add", 2}, {"sub", 2}, {"mul", 2}, {"div", 2}, {"sqrt", 1}, {"fma", 3}};

enum { OPERATIONS = sizeof operations / sizeof *operations };

static void singles(void) {
  for (int op = 0; op < OPERATIONS; ++op)
    for (int kind = 0; kind < 6; ++kind) {
      struct job j = {.shape = operations[op].operands, .n = 256, .results = 256, .steps = 256};
      row(&j, operations[op].name, "single", "scalar", kind, "1");
    }
}

static void slices(void) {
  static const char *const roundings[] = {"nearest", "approximate", "zero"};
  static const size_t sizes[] = {1, 5, 8, 30, 1000, LONGEST};
  for (int op = 0; op < OPERATIONS; ++op)
    for (uint32_t arith = 0; arith < 3; ++arith)
      for (uint32_t tier = 0; tier < 5; ++tier)
        for (int kind = 0; kind < 6; ++kind)
          for (size_t s = 0; s < sizeof sizes / sizeof *sizes; ++s)
            for (uint32_t threads = 1; threads <= 8; threads *= 8) {
              /* The other rows would not tell more. */
              if (arith && (tier || sizes[s] != 1000)) continue;
              if (kind != 1 && sizes[s] != 1000) continue;
              if (tier > 1 && sizes[s] != 1000) continue;
              if (threads > 1 && sizes[s] != LONGEST) continue;
              char name[16], size[24];
              snprintf(name, sizeof name, "slice.%s", operations[op].name);
              snprintf(size, sizeof size, "%zu", sizes[s]);
              struct job j = {.shape = 10 + operations[op].operands,
                              .opts = {.arith = arith, .tier = tier, .threads = threads},
                              .n = sizes[s],
                              .results = sizes[s],
                              .steps = (double)sizes[s]};
              row(&j, name, roundings[arith], tiers[tier], kind, size);
            }
}

static const char *const sums[] = {"plain", "compensated", "exact"};

static void reductions(void) {
  static const char *const names[] = {"sum", "dot", "norm2"};
  static const size_t sizes[] = {3, 16, 100, 1000, LONGEST};
  for (int f = 0; f < 3; ++f)
    for (uint32_t acc = 0; acc < 3; ++acc)
      for (uint32_t tier = 0; tier < 5; ++tier)
        for (int kind = 0; kind < 6; ++kind)
          for (size_t s = 0; s < sizeof sizes / sizeof *sizes; ++s)
            for (uint32_t threads = 1; threads <= 8; threads *= 8) {
              if ((kind != 1 || tier) && sizes[s] != 1000) continue;
              if (threads > 1 && sizes[s] != LONGEST) continue;
              char size[24];
              snprintf(size, sizeof size, "%zu", sizes[s]);
              struct job j = {.shape = f == 1 ? 'd' : 's',
                              .opts = {.accumulate = acc, .tier = tier, .threads = threads},
                              .n = sizes[s],
                              .results = 1,
                              .steps = (double)sizes[s]};
              row(&j, names[f], sums[acc], tiers[tier], kind, size);
            }
}

static void products(void) {
  static const size_t sizes[][3] = {{4, 4, 4},      {8, 8, 8},       {16, 16, 16},
                                    {32, 32, 32},   {64, 64, 64},    {128, 128, 128},
                                    {256, 256, 256}, {5, 7, 9},      {64, 64, 4},
                                    {4, 4, 1000}};
  for (int vector = 1; vector >= 0; --vector)
    for (uint32_t acc = 0; acc < 3; ++acc)
      for (uint32_t tier = 0; tier < 5; ++tier)
        for (int kind = 0; kind < 6; ++kind)
          for (size_t s = 0; s < sizeof sizes / sizeof *sizes; ++s)
            for (uint32_t threads = 1; threads <= 8; threads *= 8) {
              const size_t m = sizes[s][0], n = sizes[s][1], k = sizes[s][2];
              if ((kind != 1 || tier) && m != 64) continue;
              if (threads > 1 && (kind != 1 || tier)) continue;
              char size[72];
              if (vector)
                snprintf(size, sizeof size, "%zux%zu", m, k);
              else
                snprintf(size, sizeof size, "%zux%zux%zu", m, k, n);
              struct job j = {.shape = vector ? 'v' : 'm',
                              .opts = {.accumulate = acc, .tier = tier, .threads = threads},
                              .m = m,
                              .n = vector ? k : n,
                              .k = k,
                              .results = vector ? m : m * n,
                              .steps = (double)(vector ? m * k : m * n * k)};
              row(&j, vector ? "gemv" : "gemm", sums[acc], tiers[tier], kind, size);
            }
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s OLD.so NEW.so [WORD...]\n", argv[0]);
    return 2;
  }
  for (int lib = 0; lib < 2; ++lib) {
    libs[lib] = dlopen(argv[1 + lib], RTLD_NOW | RTLD_LOCAL);
    if (!libs[lib]) {
      fprintf(stderr, "%s\n", dlerror());
      return 1;
    }
  }
  words = argv + 3;
  printf("%-44s %9s %9s %7s %7s %4s %s\n", "function mode tier operands size", "old ns",
         "new ns", "median", "best", "n", "differ");
  singles();
  slices();
  reductions();
  products();
  return 0;
}

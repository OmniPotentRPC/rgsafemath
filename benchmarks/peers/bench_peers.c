/*
 * Times several libraries against each other on the same operands.
 *
 *   cc -O2 -o bench_peers bench_peers.c -ldl -lm
 *   bench_peers [-k KERNELS] [-s SHAPES] [-b MS] [-t US] [-c MS] [-o BYTES] [-r PEER]
 *               [-e PEER] ARM.so...
 *
 * Every ARM.so exports `peer_get` of peer.h. A row of the table is one kernel, one shape and
 * one peer. Rounds visit the peers in a new random order each time, so drift of the clock
 * frequency and of the load lands on all of them alike. A row gives the median, the smallest
 * and the quartiles of the time of one call, the time for each multiply-add, the speed
 * relative to the reference peer and the error of the result.
 *
 *   -k  kernels, from dot,nrm2,sum,asum,axpy,gemv,gemm,syrk,potrf. Default: all.
 *   -s  shapes. `N` is a vector of N numbers or a square matrix of order N. `MxN` is an M by N
 *       matrix for gemv and an M by N factor for syrk. `MxKxN` is an M by K times K by N
 *       product. Default: a list for each kernel.
 *   -b  milliseconds for all rounds of one kernel and shape. Default 300.
 *   -t  microseconds that one sample lasts at least. Default 20.
 *   -c  a peer whose single call takes more milliseconds than this leaves the kernel for the
 *       rest of the shapes. A comment line records it. Default 4000.
 *   -o  bytes between a 64-byte boundary and the first number of every operand: a multiple
 *       of 8 below 64. Default 0, which puts each register of eight numbers on one cache
 *       line. A block from malloc starts 16 bytes after such a boundary.
 *   -r  peer that the speed column is relative to. Default: the first peer with the kernel.
 *   -e  peer that the error column of the matrix kernels is relative to. Default: as -r.
 *
 * The error of dot, nrm2, sum and asum is relative to a sum in twice the working precision.
 * The error of the other kernels is the largest difference from the result of the -e peer,
 * divided by the largest entry of that result.
 *
 * Pin the process to one core and set the thread counts of the libraries in the environment.
 *
 * On x86-64 a `# probe` line precedes each kernel and ends the table. It gives the length of
 * one cycle of the core, from a chain of dependent integer multiplies of three cycles each,
 * and the fused multiply-adds that the core completes in one cycle, from twelve independent
 * chains of them. A core with two multiply-add units and an idle sibling thread gives 2; a
 * lower figure says that something else computed on the core while the rows below it ran.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "peer.h"

enum { MAX_PEERS = 48, MAX_ROUNDS = 2001, MIN_ROUNDS = 5, MAX_SHAPES = 96 };

enum kernel { DOT, NRM2, SUM, ASUM, AXPY, GEMV, GEMM, SYRK, POTRF, KERNELS };

static const char *const kernel_names[KERNELS] = {"dot",  "nrm2", "sum",  "asum", "axpy",
                                                  "gemv", "gemm", "syrk", "potrf"};

static const char *const default_shapes[KERNELS] = {
    [DOT] = "1,2,3,4,6,8,12,16,24,32,48,64,96,128,256,512,1024,2048,4096,16384,65536,262144,"
            "1048576,4194304",
    [NRM2] = "1,2,3,4,6,8,12,16,24,32,48,64,96,128,256,512,1024,2048,4096,16384,65536,262144,"
             "1048576,4194304",
    [SUM] = "1,2,3,4,6,8,12,16,24,32,48,64,96,128,256,512,1024,2048,4096,16384,65536,262144,"
            "1048576,4194304",
    [ASUM] = "1,2,3,4,6,8,12,16,24,32,48,64,96,128,256,512,1024,2048,4096,16384,65536,262144,"
             "1048576,4194304",
    [AXPY] = "1,2,3,4,6,8,12,16,24,32,48,64,96,128,256,512,1024,2048,4096,16384,65536,262144,"
             "1048576,4194304",
    [GEMV] = "2,3,4,6,8,16,32,64,128,256,512,1024,2048",
    [GEMM] = "2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,512,768,1024,1536,2048",
    [SYRK] = "4,8,16,32,64,128,256,512,1024,2048",
    [POTRF] = "4,8,16,32,64,128,256,512,1024,2048",
};

struct shape {
  size_t m, k, n;
};

static const peer *peers[MAX_PEERS];
static const char *peer_paths[MAX_PEERS];
static int peer_count;

static void fail(const char *what, const char *detail) {
  fprintf(stderr, "bench_peers: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
  exit(2);
}

typedef const peer *(*peer_getter)(int);

static void load(const char *path) {
  void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!lib) fail("cannot load", dlerror());
  peer_getter get;
  void *symbol = dlsym(lib, "peer_get");
  if (!symbol) fail("no peer_get in", path);
  memcpy(&get, &symbol, sizeof get);
  for (int i = 0;; ++i) {
    const peer *p = get(i);
    if (!p) break;
    if (peer_count == MAX_PEERS) fail("too many peers", NULL);
    peers[peer_count] = p;
    peer_paths[peer_count++] = path;
  }
}

static int has(const peer *p, enum kernel kernel) {
  switch (kernel) {
  case DOT:
    return p->dot != NULL;
  case NRM2:
    return p->nrm2 != NULL;
  case SUM:
    return p->sum != NULL;
  case ASUM:
    return p->asum != NULL;
  case AXPY:
    return p->axpy != NULL;
  case GEMV:
    return p->gemv != NULL;
  case GEMM:
    return p->gemm != NULL;
  case SYRK:
    return p->syrk != NULL;
  case POTRF:
    return p->potrf != NULL;
  default:
    return 0;
  }
}

static int find_peer(const char *name, enum kernel kernel) {
  for (int i = 0; i < peer_count; ++i)
    if (has(peers[i], kernel) && (!name || strcmp(name, peers[i]->name) == 0)) return i;
  return -1;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static uint64_t next_bits(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return rng_state;
}

/* Uniform on (-1, 1). */
static double signed_unit(void) { return (double)(next_bits() >> 11) * 0x1p-52 - 1.0; }

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static int by_size(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Bytes between a 64-byte boundary and the first number of an operand. */
static size_t operand_offset = 0;

static double *allocate(size_t len) {
  const size_t bytes = ((len ? len : 1) * sizeof(double) + 63) & ~(size_t)63;
  char *p = aligned_alloc(64, bytes + 64);
  if (!p) fail("out of memory", NULL);
  memset(p, 0, bytes + 64);
  return (double *)(p + operand_offset);
}

/* Frees what `allocate` returned. */
static void release_numbers(double *p) {
  if (p) free((char *)p - operand_offset);
}

static double *random_numbers(size_t len) {
  double *p = allocate(len);
  for (size_t i = 0; i < len; ++i) p[i] = signed_unit();
  return p;
}

#if defined(__x86_64__)
enum { PROBE_SAMPLES = 9, PROBE_LOOPS = 1 << 18 };

/* Nanoseconds of one cycle. The smallest sample counts: an interrupt only lengthens one. */
static double probe_cycle(void) {
  double best = INFINITY;
  for (int sample = 0; sample < PROBE_SAMPLES; ++sample) {
    uint64_t x = 0x9e3779b97f4a7c15ULL, n = PROBE_LOOPS;
    const double begin = now();
    __asm__ volatile("1:\n"
                     "imul %[x], %[x]\n"
                     "imul %[x], %[x]\n"
                     "imul %[x], %[x]\n"
                     "imul %[x], %[x]\n"
                     "dec %[n]\n"
                     "jnz 1b\n"
                     : [x] "+r"(x), [n] "+r"(n)
                     :
                     : "cc");
    const double ns = (now() - begin) / ((double)PROBE_LOOPS * 4.0 * 3.0);
    if (ns < best) best = ns;
  }
  return best;
}

/* Fused multiply-adds in one cycle. The median counts: a busy sibling is no outlier. */
static double probe_fma(double cycle_ns) {
  double rate[PROBE_SAMPLES];
  if (!__builtin_cpu_supports("fma")) return 0.0;
  for (int sample = 0; sample < PROBE_SAMPLES; ++sample) {
    uint64_t n = PROBE_LOOPS;
    const double begin = now();
    __asm__ volatile("vxorpd %%xmm0, %%xmm0, %%xmm0\n"
                     "vxorpd %%xmm1, %%xmm1, %%xmm1\n"
                     "vxorpd %%xmm2, %%xmm2, %%xmm2\n"
                     "vxorpd %%xmm3, %%xmm3, %%xmm3\n"
                     "vxorpd %%xmm4, %%xmm4, %%xmm4\n"
                     "vxorpd %%xmm5, %%xmm5, %%xmm5\n"
                     "vxorpd %%xmm6, %%xmm6, %%xmm6\n"
                     "vxorpd %%xmm7, %%xmm7, %%xmm7\n"
                     "vxorpd %%xmm8, %%xmm8, %%xmm8\n"
                     "vxorpd %%xmm9, %%xmm9, %%xmm9\n"
                     "vxorpd %%xmm10, %%xmm10, %%xmm10\n"
                     "vxorpd %%xmm11, %%xmm11, %%xmm11\n"
                     "vxorpd %%xmm12, %%xmm12, %%xmm12\n"
                     "1:\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm0\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm1\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm2\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm3\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm4\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm5\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm6\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm7\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm8\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm9\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm10\n"
                     "vfmadd231sd %%xmm12, %%xmm12, %%xmm11\n"
                     "dec %[n]\n"
                     "jnz 1b\n"
                     : [n] "+r"(n)
                     :
                     : "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
                       "xmm8", "xmm9", "xmm10", "xmm11", "xmm12");
    rate[sample] = (double)PROBE_LOOPS * 12.0 * cycle_ns / (now() - begin);
  }
  qsort(rate, PROBE_SAMPLES, sizeof(double), by_size);
  return rate[PROBE_SAMPLES / 2];
}

static void probe(void) {
  const double cycle_ns = probe_cycle();
  printf("# probe\tcycle_ns\t%.5f\tghz\t%.3f\tfma_per_cycle\t%.3f\n", cycle_ns, 1.0 / cycle_ns,
         probe_fma(cycle_ns));
  fflush(stdout);
}
#else
static void probe(void) {}
#endif

/* Operands of one kernel and shape. */
struct operands {
  enum kernel kernel;
  struct shape shape;
  /* x of the vector kernels, A of the matrix kernels. */
  double *a;
  /* y of dot, x of gemv, B of gemm. */
  double *b;
  /* y of axpy and gemv, C of gemm and syrk, the matrix that potrf factors. */
  double *out;
  /* What `out` holds before a call of axpy or potrf. */
  double *keep;
  /* Result of the peer that the errors are relative to. */
  double *want;
  size_t out_len;
  double alpha;
};

static volatile double sink;

static void run(const peer *p, struct operands *o) {
  const struct shape s = o->shape;
  switch (o->kernel) {
  case DOT:
    sink = p->dot(o->a, o->b, s.n);
    break;
  case NRM2:
    sink = p->nrm2(o->a, s.n);
    break;
  case SUM:
    sink = p->sum(o->a, s.n);
    break;
  case ASUM:
    sink = p->asum(o->a, s.n);
    break;
  case AXPY:
    /* The sign alternates, so `out` stays near what it was. */
    o->alpha = -o->alpha;
    p->axpy(o->alpha, o->a, o->out, s.n);
    break;
  case GEMV:
    p->gemv(o->a, s.m, s.n, o->b, o->out);
    break;
  case GEMM:
    p->gemm(o->a, o->b, s.m, s.k, s.n, o->out);
    break;
  case SYRK:
    p->syrk(o->a, s.m, s.k, o->out);
    break;
  case POTRF:
    memcpy(o->out, o->keep, o->out_len * sizeof(double));
    sink = p->potrf(o->out, s.m);
    break;
  default:
    break;
  }
}

/* Multiply-adds of one call. */
static double work(enum kernel kernel, struct shape s) {
  const double m = (double)s.m, k = (double)s.k, n = (double)s.n;
  switch (kernel) {
  case GEMV:
    return m * n;
  case GEMM:
    return m * k * n;
  case SYRK:
    return 0.5 * m * (m + 1.0) * k;
  case POTRF:
    return m * m * m / 6.0;
  default:
    return n;
  }
}

static struct operands prepare(enum kernel kernel, struct shape s) {
  struct operands o = {.kernel = kernel, .shape = s, .alpha = 0x1p-3};
  switch (kernel) {
  case DOT:
    o.a = random_numbers(s.n);
    o.b = random_numbers(s.n);
    break;
  case NRM2:
  case SUM:
  case ASUM:
    o.a = random_numbers(s.n);
    break;
  case AXPY:
    o.a = random_numbers(s.n);
    o.keep = random_numbers(s.n);
    o.out_len = s.n;
    break;
  case GEMV:
    o.a = random_numbers(s.m * s.n);
    o.b = random_numbers(s.n);
    o.out_len = s.m;
    break;
  case GEMM:
    o.a = random_numbers(s.m * s.k);
    o.b = random_numbers(s.k * s.n);
    o.out_len = s.m * s.n;
    break;
  case SYRK:
    o.a = random_numbers(s.m * s.k);
    o.out_len = s.m * s.m;
    break;
  case POTRF:
    /* Symmetric with a dominant diagonal, so positive definite. */
    o.keep = random_numbers(s.m * s.m);
    for (size_t j = 0; j < s.m; ++j) {
      for (size_t i = 0; i < j; ++i) o.keep[j + i * s.m] = o.keep[i + j * s.m];
      o.keep[j + j * s.m] = (double)s.m + fabs(o.keep[j + j * s.m]);
    }
    o.out_len = s.m * s.m;
    break;
  default:
    break;
  }
  if (o.out_len) {
    o.out = allocate(o.out_len);
    o.want = allocate(o.out_len);
    if (kernel == AXPY) memcpy(o.out, o.keep, o.out_len * sizeof(double));
  }
  return o;
}

static void release(struct operands *o) {
  release_numbers(o->a);
  release_numbers(o->b);
  release_numbers(o->out);
  release_numbers(o->keep);
  release_numbers(o->want);
}

/* A sum in twice the working precision. */
struct twofold {
  double high, low;
};

static void add_twofold(struct twofold *sum, double value, double tail) {
  const double t = sum->high + value;
  const double z = t - sum->high;
  sum->low += ((sum->high - (t - z)) + (value - z)) + tail;
  sum->high = t;
}

static struct twofold reference(const struct operands *o) {
  struct twofold sum = {0.0, 0.0};
  for (size_t i = 0; i < o->shape.n; ++i) {
    const double x = o->a[i];
    switch (o->kernel) {
    case DOT: {
      const double p = x * o->b[i];
      add_twofold(&sum, p, fma(x, o->b[i], -p));
      break;
    }
    case NRM2: {
      const double p = x * x;
      add_twofold(&sum, p, fma(x, x, -p));
      break;
    }
    case SUM:
      add_twofold(&sum, x, 0.0);
      break;
    default:
      add_twofold(&sum, fabs(x), 0.0);
      break;
    }
  }
  return sum;
}

static double reduction_error(const struct operands *o, double got) {
  const struct twofold sum = reference(o);
  long double want = (long double)sum.high + (long double)sum.low;
  if (o->kernel == NRM2) want = sqrtl(want);
  const long double difference = fabsl((long double)got - want);
  return (double)(want != 0.0L ? difference / fabsl(want) : difference);
}

/* The largest difference of two results, relative to the largest entry of `want`. */
static double matrix_error(const struct operands *o) {
  const size_t rows = o->kernel == AXPY || o->kernel == GEMV ? o->out_len : o->shape.m;
  const size_t cols = o->out_len / (rows ? rows : 1);
  const int lower = o->kernel == SYRK || o->kernel == POTRF;
  double most = 0.0, scale = 0.0;
  int not_a_number = 0;
  for (size_t j = 0; j < cols; ++j)
    for (size_t i = lower ? j : 0; i < rows; ++i) {
      const double want = o->want[i + j * rows], got = o->out[i + j * rows];
      const double d = fabs(got - want);
      /* A NaN must not pass as a small difference. */
      if (d != d) not_a_number = 1;
      if (d > most) most = d;
      if (fabs(want) > scale) scale = fabs(want);
    }
  if (not_a_number) return NAN;
  return scale > 0.0 ? most / scale : most;
}

static void reset_output(struct operands *o) {
  if (o->kernel == AXPY) {
    memcpy(o->out, o->keep, o->out_len * sizeof(double));
    o->alpha = 0x1p-3;
  } else if (o->out_len && o->kernel != POTRF) {
    memset(o->out, 0, o->out_len * sizeof(double));
  }
}

static double samples[MAX_PEERS][MAX_ROUNDS];

struct options {
  double budget_ns, sample_ns, cap_ns;
  const char *speed_peer, *error_peer;
};

/* Peers that were too slow at an earlier shape of the kernel. */
static int over_cap[MAX_PEERS];

static void measure(enum kernel kernel, struct shape s, const struct options *opt) {
  int active[MAX_PEERS], order[MAX_PEERS], count = 0;
  unsigned long reps[MAX_PEERS];
  double total = 0.0;
  struct operands o = prepare(kernel, s);

  for (int i = 0; i < peer_count; ++i) {
    if (!has(peers[i], kernel) || over_cap[i]) continue;
    /* The first call may start threads, fill tables and touch new pages. */
    run(peers[i], &o);
    double begin = now();
    run(peers[i], &o);
    double elapsed = now() - begin;
    if (elapsed > opt->cap_ns) {
      over_cap[i] = 1;
      printf("# over the cap: %s %s %zux%zux%zu took %.4g ms for one call\n",
             kernel_names[kernel], peers[i]->name, s.m, s.k, s.n, elapsed * 1e-6);
      continue;
    }
    unsigned long r = 1;
    while (elapsed < opt->sample_ns && r < (1UL << 24)) {
      r *= 2;
      begin = now();
      for (unsigned long c = 0; c < r; ++c) run(peers[i], &o);
      elapsed = now() - begin;
    }
    reps[i] = r;
    total += elapsed;
    active[count++] = i;
  }
  if (count == 0) {
    release(&o);
    return;
  }

  double wanted = opt->budget_ns / total;
  if (wanted > MAX_ROUNDS) wanted = MAX_ROUNDS;
  if (wanted < MIN_ROUNDS) wanted = MIN_ROUNDS;
  const int rounds = (int)wanted | 1;
  for (int i = 0; i < count; ++i) order[i] = active[i];
  for (int r = 0; r < rounds; ++r) {
    for (int i = count - 1; i > 0; --i) {
      const int j = (int)(next_bits() % (uint64_t)(i + 1));
      const int swap = order[i];
      order[i] = order[j];
      order[j] = swap;
    }
    for (int i = 0; i < count; ++i) {
      const int p = order[i];
      const double begin = now();
      for (unsigned long c = 0; c < reps[p]; ++c) run(peers[p], &o);
      samples[p][r] = (now() - begin) / (double)reps[p];
    }
  }

  int speed = find_peer(opt->speed_peer, kernel);
  if (speed < 0 || over_cap[speed]) speed = active[0];
  int error = find_peer(opt->error_peer ? opt->error_peer : opt->speed_peer, kernel);
  if (error < 0 || over_cap[error]) error = speed;
  if (o.out_len) {
    reset_output(&o);
    run(peers[error], &o);
    memcpy(o.want, o.out, o.out_len * sizeof(double));
  }

  qsort(samples[speed], (size_t)rounds, sizeof(double), by_size);
  const double base = samples[speed][rounds / 2];
  for (int i = 0; i < count; ++i) {
    const int p = active[i];
    if (p != speed) qsort(samples[p], (size_t)rounds, sizeof(double), by_size);
    const double median = samples[p][rounds / 2];
    double err;
    reset_output(&o);
    run(peers[p], &o);
    err = o.out_len ? matrix_error(&o) : reduction_error(&o, sink);
    printf("%s\t%zu\t%zu\t%zu\t%s\t%lu\t%d\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.4f\t%.3g\n",
           kernel_names[kernel], s.m, s.k, s.n, peers[p]->name, reps[p], rounds, median,
           samples[p][0], samples[p][rounds / 4], samples[p][(3 * rounds) / 4],
           median / work(kernel, s), base / median, err);
  }
  fflush(stdout);
  release(&o);
}

static size_t parse_shapes(const char *list, struct shape *out) {
  size_t count = 0;
  const char *at = list;
  while (*at) {
    char *end;
    size_t part[3], parts = 0;
    for (;;) {
      const unsigned long long v = strtoull(at, &end, 10);
      if (end == at || v == 0) fail("bad shape list", list);
      if (parts == 3) fail("bad shape list", list);
      part[parts++] = (size_t)v;
      at = end;
      if (*at != 'x') break;
      ++at;
    }
    if (count == MAX_SHAPES) fail("too many shapes", NULL);
    if (parts == 1) out[count++] = (struct shape){part[0], part[0], part[0]};
    if (parts == 2) out[count++] = (struct shape){part[0], part[1], part[1]};
    if (parts == 3) out[count++] = (struct shape){part[0], part[1], part[2]};
    if (*at == ',') ++at;
    else if (*at) fail("bad shape list", list);
  }
  return count;
}

int main(int argc, char **argv) {
  struct options opt = {.budget_ns = 300e6, .sample_ns = 20e3, .cap_ns = 4000e6};
  const char *kernels = NULL, *shapes = NULL;
  int c;
  while ((c = getopt(argc, argv, "k:s:b:t:c:o:r:e:")) != -1) {
    switch (c) {
    case 'k':
      kernels = optarg;
      break;
    case 's':
      shapes = optarg;
      break;
    case 'b':
      opt.budget_ns = atof(optarg) * 1e6;
      break;
    case 't':
      opt.sample_ns = atof(optarg) * 1e3;
      break;
    case 'c':
      opt.cap_ns = atof(optarg) * 1e6;
      break;
    case 'o':
      operand_offset = (size_t)strtoul(optarg, NULL, 10);
      if (operand_offset % 8 != 0 || operand_offset >= 64)
        fail("the offset is a multiple of 8 below 64", optarg);
      break;
    case 'r':
      opt.speed_peer = optarg;
      break;
    case 'e':
      opt.error_peer = optarg;
      break;
    default:
      fail("usage: bench_peers [-k KERNELS] [-s SHAPES] [-b MS] [-t US] [-c MS] [-o BYTES] "
           "[-r PEER] [-e PEER] ARM.so...",
           NULL);
    }
  }
  if (optind == argc) fail("no arm given", NULL);
  for (int i = optind; i < argc; ++i) load(argv[i]);
  if (peer_count == 0) fail("the arms hold no peer", NULL);

  for (int i = 0; i < peer_count; ++i)
    printf("# peer\t%s\t%s\t%s\n", peers[i]->name, peers[i]->detail ? peers[i]->detail : "-",
           peer_paths[i]);
  printf("# budget_ms\t%.6g\tsample_us\t%.6g\tcap_ms\t%.6g\toffset_bytes\t%zu\n",
         opt.budget_ns * 1e-6, opt.sample_ns * 1e-3, opt.cap_ns * 1e-6, operand_offset);
  printf("kernel\tm\tk\tn\tpeer\treps\trounds\tmedian_ns\tmin_ns\tq1_ns\tq3_ns\tns_per_op\t"
         "speed\terror\n");

  for (int kernel = 0; kernel < KERNELS; ++kernel) {
    static struct shape list[MAX_SHAPES];
    const char *name = kernel_names[kernel];
    if (kernels) {
      const size_t len = strlen(name);
      const char *at = kernels;
      int found = 0;
      while (at && *at) {
        const char *end = strchr(at, ',');
        const size_t span = end ? (size_t)(end - at) : strlen(at);
        if (span == len && strncmp(at, name, len) == 0) found = 1;
        at = end ? end + 1 : NULL;
      }
      if (!found) continue;
    }
    if (find_peer(NULL, (enum kernel)kernel) < 0) continue;
    const size_t count = parse_shapes(shapes ? shapes : default_shapes[kernel], list);
    memset(over_cap, 0, sizeof over_cap);
    probe();
    for (size_t i = 0; i < count; ++i) measure((enum kernel)kernel, list[i], &opt);
  }
  probe();
  return 0;
}

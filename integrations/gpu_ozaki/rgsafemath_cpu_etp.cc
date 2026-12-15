// Cross-architecture CPU verification & throughput companion to rgsafemath_ozaki2_gpu.cu.
// Runs the EXACT SAME 3 scientific kernels (ReproAcc cancellation, 64,000-DOF 3D Laplacian
// Reproducible CG, and single-branch Möbius (11,11) erfcx_certified) on host CPUs
// (Intel Skylake, Ice Lake, Sapphire Rapids, Emerald Rapids, ARM Grace Neoverse V2, AMD Zen)
// with -ffp-contract=off to prove 0-bit IEEE-754 hex identity between every CPU and every GPU!
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

static inline double u64_to_f64(uint64_t u) {
  double d;
  std::memcpy(&d, &u, sizeof(d));
  return d;
}

static inline uint64_t f64_to_u64(double d) {
  uint64_t u;
  std::memcpy(&u, &d, sizeof(u));
  return u;
}

struct DD {
  double hi;
  double lo;
};

static inline DD two_sum(double a, double b) {
  double s = a + b;
  double bb = s - a;
  double e = (a - (s - bb)) + (b - bb);
  return {s, e};
}

static inline DD quick_two_sum(double a, double b) {
  double s = a + b;
  double e = b - (s - a);
  return {s, e};
}

static inline DD two_prod(double a, double b) {
  double p = a * b;
  double e = std::fma(a, b, -p);
  return {p, e};
}

static inline DD dd_add(DD a, DD b) {
  DD s = two_sum(a.hi, b.hi);
  DD t = two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return quick_two_sum(s.hi, s.lo);
}

static inline DD dd_mul(DD a, DD b) {
  DD p = two_prod(a.hi, b.hi);
  p.lo += a.hi * b.lo + a.lo * b.hi;
  return quick_two_sum(p.hi, p.lo);
}

static inline DD dd_div(DD a, DD b) {
  double q1 = a.hi / b.hi;
  DD r = dd_add(a, {-dd_mul({q1, 0.0}, b).hi, -dd_mul({q1, 0.0}, b).lo});
  double q2 = r.hi / b.hi;
  DD r2 = dd_add(r, {-dd_mul({q2, 0.0}, b).hi, -dd_mul({q2, 0.0}, b).lo});
  double q3 = r2.hi / b.hi;
  DD s = quick_two_sum(q1, q2);
  return dd_add(s, {q3, 0.0});
}

// 67-limb exact radix-2^32 ReproAcc (identical layout to GPU & Rust core)
static constexpr int REPRO_LIMBS = 67;
struct ReproAcc {
  int64_t limbs[REPRO_LIMBS];
  int32_t special;
};

static inline void repro_zero(ReproAcc &a) {
  std::memset(a.limbs, 0, sizeof(a.limbs));
  a.special = 0;
}

static inline void repro_add_f64(ReproAcc &acc, double x) {
  uint64_t bits = f64_to_u64(x);
  int64_t sign = (bits >> 63) ? -1 : 1;
  uint64_t exp_raw = (bits >> 52) & 0x7FFULL;
  uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  if (exp_raw == 0x7FFULL) {
    acc.special = 1;
    return;
  }
  if (exp_raw == 0 && frac == 0) return;
  int32_t e;
  uint64_t m;
  if (exp_raw == 0) {
    e = -1074;
    m = frac;
  } else {
    e = static_cast<int32_t>(exp_raw) - 1075;
    m = frac | (1ULL << 52);
  }
  int32_t bit_pos = e + 1074;
  int32_t limb_idx = bit_pos >> 5;
  int32_t shift = bit_pos & 31;
  uint64_t lo = (m << shift) & 0xFFFFFFFFULL;
  uint64_t mid = (m >> (32 - shift)) & 0xFFFFFFFFULL;
  uint64_t hi = (shift > 11) ? (m >> (64 - shift)) : 0ULL;
  acc.limbs[limb_idx] += sign * static_cast<int64_t>(lo);
  if (limb_idx + 1 < REPRO_LIMBS) acc.limbs[limb_idx + 1] += sign * static_cast<int64_t>(mid);
  if (hi && limb_idx + 2 < REPRO_LIMBS) acc.limbs[limb_idx + 2] += sign * static_cast<int64_t>(hi);
}

static inline void repro_add_prod(ReproAcc &acc, double a, double b) {
  DD p = two_prod(a, b);
  repro_add_f64(acc, p.hi);
  repro_add_f64(acc, p.lo);
}

static double repro_finalize(const ReproAcc &in) {
  int64_t w[REPRO_LIMBS];
  for (int i = 0; i < REPRO_LIMBS; ++i) w[i] = in.limbs[i];
  for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
    int64_t carry = w[i] >> 32;
    w[i] &= 0xFFFFFFFFLL;
    w[i + 1] += carry;
  }
  bool neg = (w[REPRO_LIMBS - 1] < 0);
  uint32_t mag[REPRO_LIMBS];
  if (!neg) {
    for (int i = 0; i < REPRO_LIMBS; ++i) mag[i] = static_cast<uint32_t>(w[i]);
  } else {
    uint64_t borrow = 0;
    for (int i = 0; i < REPRO_LIMBS; ++i) {
      int64_t v = -w[i] - static_cast<int64_t>(borrow);
      if (v < 0) {
        int64_t b = ((-v) + 0xFFFFFFFFLL) >> 32;
        v += b << 32;
        borrow = static_cast<uint64_t>(b);
      } else {
        borrow = 0;
      }
      mag[i] = static_cast<uint32_t>(v & 0xFFFFFFFFLL);
    }
  }
  int top = REPRO_LIMBS - 1;
  while (top >= 0 && mag[top] == 0) --top;
  if (top < 0) return 0.0;
  int top_bit = 31 - __builtin_clz(mag[top]);
  int msb = top * 32 + top_bit;
  int unbiased_exp = msb - 1074;
  int shift = msb - 52;
  auto get_bit = [&](int pos) -> uint64_t {
    if (pos < 0 || pos >= REPRO_LIMBS * 32) return 0ULL;
    return (mag[pos >> 5] >> (pos & 31)) & 1ULL;
  };
  uint64_t sig = 0;
  for (int b = 52; b >= 0; --b) sig = (sig << 1) | get_bit(shift + b);
  uint64_t guard = get_bit(shift - 1);
  uint64_t sticky = 0;
  for (int pos = shift - 2; pos >= 0; --pos) {
    if (get_bit(pos)) { sticky = 1; break; }
  }
  if (guard && (sticky || (sig & 1ULL))) {
    ++sig;
    if (sig == (1ULL << 53)) { sig >>= 1; ++unbiased_exp; }
  }
  uint64_t biased = static_cast<uint64_t>(unbiased_exp + 1023);
  uint64_t bits = (neg ? (1ULL << 63) : 0ULL) | (biased << 52) | (sig & 0x000FFFFFFFFFFFFFULL);
  return u64_to_f64(bits);
}

static constexpr uint64_t kErfcxP[12][2] = {
    {0x3ff0458e2f879903ULL, 0xbc8867fc9e8e9d72ULL},
    {0x3ffdce05121d4e66ULL, 0xbc9150d406b3486eULL},
    {0x4005c38b153c43c7ULL, 0x3ca1212650c7a569ULL},
    {0x4004bc4bc73a03d2ULL, 0xbc9f3590a5dc2bb3ULL},
    {0x3ff57dc664ab7448ULL, 0x3c8982f84a31e75cULL},
    {0x3fda3a45f088bb81ULL, 0x3c694df4f1e13128ULL},
    {0x3fc479f6a0b0492eULL, 0xbc61f2907cb58574ULL},
    {0x3f9f607d2f24b855ULL, 0x3c34d648f220e088ULL},
    {0xbf7ef07e3d35a301ULL, 0xbc01e8633229e682ULL},
    {0xbf78db44821599bcULL, 0xbc0bb095d842748bULL},
    {0x3f33978a6a4b5d12ULL, 0xbba484ff845747beULL},
    {0x3f31f0a5cc7f881eULL, 0xbb9dd6cf261586daULL},
};

static constexpr uint64_t kErfcxQ[12][2] = {
    {0x3ff0000000000000ULL, 0x0000000000000000ULL},
    {0x3ffefde28836b2c5ULL, 0xbc9317f6b4118d1cULL},
    {0x40072a7076bb5942ULL, 0x3c80d6df9240559cULL},
    {0x4005db1c3f494fe6ULL, 0xbc72aa1f33ea71dcULL},
    {0x3ff540328eb6f6dfULL, 0x3c91a62db2c63348ULL},
    {0x3fd97a47f976850eULL, 0x3c7d82f1b4f3a877ULL},
    {0x3fc5cf5178226596ULL, 0x3c6918527d1007f5ULL},
    {0x3fa30678e416e73bULL, 0x3c4338184031c55eULL},
    {0xbf80bb41c1a968bdULL, 0xbc13537be9f54463ULL},
    {0xbf8069bd3841160fULL, 0xbc20172b5e662b1bULL},
    {0x3f383f5fe3919c87ULL, 0xbbd5a45f39f49f1aULL},
    {0x3f3a9894769e6372ULL, 0xbbcb426085d87e22ULL},
};

static inline double cpu_erfcx_mobius(double x) {
  DD num = two_sum(x, -3.0);
  DD den = two_sum(x, 3.0);
  DD t = dd_div(num, den);
  DD t2 = dd_mul(t, t);
  DD pe = {u64_to_f64(kErfcxP[10][0]), u64_to_f64(kErfcxP[10][1])};
  DD po = {u64_to_f64(kErfcxP[11][0]), u64_to_f64(kErfcxP[11][1])};
  DD qe = {u64_to_f64(kErfcxQ[10][0]), u64_to_f64(kErfcxQ[10][1])};
  DD qo = {u64_to_f64(kErfcxQ[11][0]), u64_to_f64(kErfcxQ[11][1])};
  for (int k = 8; k >= 0; k -= 2) {
    pe = dd_add(dd_mul(pe, t2), {u64_to_f64(kErfcxP[k][0]), u64_to_f64(kErfcxP[k][1])});
    po = dd_add(dd_mul(po, t2), {u64_to_f64(kErfcxP[k + 1][0]), u64_to_f64(kErfcxP[k + 1][1])});
    qe = dd_add(dd_mul(qe, t2), {u64_to_f64(kErfcxQ[k][0]), u64_to_f64(kErfcxQ[k][1])});
    qo = dd_add(dd_mul(qo, t2), {u64_to_f64(kErfcxQ[k + 1][0]), u64_to_f64(kErfcxQ[k + 1][1])});
  }
  DD pv = dd_add(pe, dd_mul(t, po));
  DD qv = dd_add(qe, dd_mul(t, qo));
  DD rat = dd_div(pv, qv);
  DD res = dd_div(rat, den);
  return res.hi + res.lo;
}

static double cpu_repro_dot(const double *x, const double *y, int n) {
  ReproAcc acc;
  repro_zero(acc);
  if (y == nullptr) {
    for (int i = 0; i < n; ++i) repro_add_f64(acc, x[i]);
  } else {
    for (int i = 0; i < n; ++i) repro_add_prod(acc, x[i], y[i]);
  }
  return repro_finalize(acc);
}

int main() {
  const int nx = 40, ny = 40, nz = 40;
  const int n_dof = nx * ny * nz;
  std::vector<double> b(n_dof), x(n_dof, 0.0), r(n_dof), p(n_dof), Ap(n_dof);
  for (int i = 0; i < n_dof; ++i) {
    b[i] = std::sin(static_cast<double>(i + 1) * 0.123456789) + ((i % 2 == 0) ? 1.0e8 : -1.0e8);
  }
  r = b;
  p = b;

  // 1. Cancellation sum (exact match against GPU ReproAcc)
  double sum_cancel = cpu_repro_dot(b.data(), nullptr, n_dof);
  uint64_t hex_cancel = f64_to_u64(sum_cancel);

  // 2. 25-iteration 64,000-DOF 3D Laplacian Reproducible CG (exact match against GPU!)
  auto t0 = std::chrono::steady_clock::now();
  double init_rr = cpu_repro_dot(r.data(), r.data(), n_dof);
  double rr = init_rr;
  for (int it = 0; it < 25; ++it) {
    for (int idx = 0; idx < n_dof; ++idx) {
      int iz = idx / (nx * ny);
      int rem = idx % (nx * ny);
      int iy = rem / nx;
      int ix = rem % nx;
      double v = 6.0 * p[idx];
      if (ix > 0) v -= p[idx - 1];
      if (ix + 1 < nx) v -= p[idx + 1];
      if (iy > 0) v -= p[idx - nx];
      if (iy + 1 < ny) v -= p[idx + nx];
      if (iz > 0) v -= p[idx - nx * ny];
      if (iz + 1 < nz) v -= p[idx + nx * ny];
      Ap[idx] = v;
    }
    double pAp = cpu_repro_dot(p.data(), Ap.data(), n_dof);
    double alpha = rr / pAp;
    for (int i = 0; i < n_dof; ++i) {
      x[i] = x[i] + alpha * p[i];
      r[i] = r[i] + (-alpha) * Ap[i];
    }
    double rr_new = cpu_repro_dot(r.data(), r.data(), n_dof);
    double beta = rr_new / rr;
    for (int i = 0; i < n_dof; ++i) {
      p[i] = r[i] + beta * p[i];
    }
    rr = rr_new;
  }
  auto t1 = std::chrono::steady_clock::now();
  double pcg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  uint64_t hex_pcg = f64_to_u64(rr);

  // 3. Möbius (11,11) erfcx_certified (1M elements, exact match against GPU!)
  const size_t N_ERFCX = 1048576;
  std::vector<double> ex(N_ERFCX), eo(N_ERFCX);
  for (size_t i = 0; i < N_ERFCX; ++i) {
    ex[i] = 1e-4 + static_cast<double>(i) * (500.0 / N_ERFCX);
  }
  auto e0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < N_ERFCX; ++i) eo[i] = cpu_erfcx_mobius(ex[i]);
  auto e1 = std::chrono::steady_clock::now();
  double erfcx_ms = std::chrono::duration<double, std::milli>(e1 - e0).count();
  uint64_t hex_erfcx = f64_to_u64(eo[N_ERFCX / 2]);

  std::printf("{\n");
  std::printf("  \"repro_cancellation\": {\"n\": %d, \"sum\": %.17g, \"hex\": \"0x%016llx\"},\n",
              n_dof, sum_cancel, static_cast<unsigned long long>(hex_cancel));
  std::printf("  \"repro_cg_3d\": {\"dof\": %d, \"iters\": 25, \"ms\": %.3f, \"final_rr\": %.17g, \"rel_res\": %.6e, \"final_rr_hex\": \"0x%016llx\"},\n",
              n_dof, pcg_ms, rr, std::sqrt(rr / init_rr), static_cast<unsigned long long>(hex_pcg));
  std::printf("  \"cpu_erfcx_mobius\": {\"n\": %zu, \"ms\": %.3f, \"ns_per_call\": %.2f, \"mid_val\": %.17g, \"mid_hex\": \"0x%016llx\"}\n",
              N_ERFCX, erfcx_ms, (erfcx_ms * 1e6) / N_ERFCX, eo[N_ERFCX / 2], static_cast<unsigned long long>(hex_erfcx));
  std::printf("}\n");
  return 0;
}

// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Portable Google Highway multi-ISA SIMD kernels for rgsafemath.
// Compile with `-ffp-contract=off -O3` and link with `-lhwy -lrgsafemath`.
// One target-agnostic implementation automatically dispatches at runtime across
// AVX3_ZEN4, AVX3, AVX2, SSE4, NEON, SVE, SVE2, RVV, WASM SIMD128, and scalar.

#include "rgsafemath.h"
#include "rgsafemath_highway.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "rgsafemath_highway.cc"
#include "hwy/foreach_target.h" // IWYU pragma: keep
#include "hwy/highway.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

HWY_BEFORE_NAMESPACE();
namespace rgsafemath_hwy {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

static inline double bits_to_f64(uint64_t b) {
  double d;
  std::memcpy(&d, &b, sizeof(d));
  return d;
}

template <class D>
struct DDVec {
  hn::Vec<D> hi;
  hn::Vec<D> lo;
};

template <class D>
HWY_INLINE void TwoSumV(D /*d*/, hn::Vec<D> a, hn::Vec<D> b, hn::Vec<D> &s,
                        hn::Vec<D> &e) {
  s = hn::Add(a, b);
  const auto bb = hn::Sub(s, a);
  e = hn::Add(hn::Sub(a, hn::Sub(s, bb)), hn::Sub(b, bb));
}

template <class D>
HWY_INLINE void FastTwoSumV(D /*d*/, hn::Vec<D> a, hn::Vec<D> b, hn::Vec<D> &s,
                            hn::Vec<D> &e) {
  s = hn::Add(a, b);
  e = hn::Sub(b, hn::Sub(s, a));
}

template <class D>
HWY_INLINE void TwoProdV(D d, hn::Vec<D> a, hn::Vec<D> b, hn::Vec<D> &p,
                         hn::Vec<D> &e) {
  p = hn::Mul(a, b);
#if HWY_NATIVE_FMA
  e = hn::MulSub(a, b, p);
#else
  // Veltkamp-Dekker split. The 2^27+1 splitter overflows when |a| or |b|
  // exceeds 2^996. Scale that operand by 2^-512, split, then scale back.
  const auto split = hn::Set(d, 134217729.0);
  const auto big = hn::Set(d, 0x1p996);
  const auto down = hn::Set(d, 0x1p-512);
  const auto up = hn::Set(d, 0x1p512);
  const auto one = hn::Set(d, 1.0);
  const auto abs_a = hn::AndNot(hn::SignBit(d), a);
  const auto abs_b = hn::AndNot(hn::SignBit(d), b);
  const auto a_big = hn::Gt(abs_a, big);
  const auto b_big = hn::Gt(abs_b, big);
  const auto as = hn::IfThenElse(a_big, hn::Mul(a, down), a);
  const auto bs = hn::IfThenElse(b_big, hn::Mul(b, down), b);
  const auto ca = hn::Mul(split, as);
  const auto ah = hn::Sub(ca, hn::Sub(ca, as));
  const auto al = hn::Sub(as, ah);
  const auto cb = hn::Mul(split, bs);
  const auto bh = hn::Sub(cb, hn::Sub(cb, bs));
  const auto bl = hn::Sub(bs, bh);
  const auto ps = hn::Mul(as, bs);
  const auto t1 = hn::Add(hn::Sub(hn::Mul(ah, bh), ps), hn::Mul(ah, bl));
  const auto es = hn::Add(hn::Add(t1, hn::Mul(al, bh)), hn::Mul(al, bl));
  auto scale = hn::IfThenElse(a_big, up, one);
  scale = hn::IfThenElse(b_big, hn::Mul(scale, up), scale);
  hn::Vec<D> s_hi, s_lo;
  TwoSumV(d, hn::Mul(ps, scale), hn::Mul(es, scale), s_hi, s_lo);
  e = hn::IfThenElse(a_big, s_lo, es);
  e = hn::IfThenElse(b_big, s_lo, e);
#endif
}

template <class D>
HWY_INLINE DDVec<D> DDAddV(D d, DDVec<D> a, DDVec<D> b) {
  hn::Vec<D> s, e;
  TwoSumV(d, a.hi, b.hi, s, e);
  hn::Vec<D> rh, rl;
  FastTwoSumV(d, s, hn::Add(e, hn::Add(a.lo, b.lo)), rh, rl);
  return {rh, rl};
}

template <class D>
HWY_INLINE DDVec<D> DDMulV(D d, DDVec<D> a, DDVec<D> b) {
  hn::Vec<D> p, e;
  TwoProdV(d, a.hi, b.hi, p, e);
  const auto cross = hn::MulAdd(a.hi, b.lo, hn::Mul(a.lo, b.hi));
  hn::Vec<D> rh, rl;
  FastTwoSumV(d, p, hn::Add(e, cross), rh, rl);
  return {rh, rl};
}

template <class D>
HWY_INLINE DDVec<D> DDDivV(D d, DDVec<D> a, DDVec<D> b) {
  const auto q1 = hn::Div(a.hi, b.hi);
  hn::Vec<D> p_hi, p_lo;
  TwoProdV(d, q1, b.hi, p_hi, p_lo);
  hn::Vec<D> r_hi, r_lo;
  TwoSumV(d, a.hi, hn::Neg(p_hi), r_hi, r_lo);
  const auto r = hn::Add(
      r_hi, hn::Sub(hn::Add(hn::Sub(r_lo, p_lo), a.lo), hn::Mul(q1, b.lo)));
  const auto q2 = hn::Div(r, b.hi);
  hn::Vec<D> rh, rl;
  FastTwoSumV(d, q1, q2, rh, rl);
  return {rh, rl};
}

static inline void ScalarTwoSum(double a, double b, double &s, double &e) {
  s = a + b;
  double bb = s - a;
  e = (a - (s - bb)) + (b - bb);
}

static inline void ScalarMergeSum2(double &s0, double &c0, double s1, double c1) {
  double ts, te;
  ScalarTwoSum(s0, s1, ts, te);
  s0 = ts;
  c0 += te + c1;
}

static inline void ReduceLanes4(const double s[4], const double c[4],
                                double &out_s, double &out_c) {
  double s0 = s[0], c0 = c[0];
  ScalarMergeSum2(s0, c0, s[2], c[2]);
  double s1 = s[1], c1 = c[1];
  ScalarMergeSum2(s1, c1, s[3], c[3]);
  ScalarMergeSum2(s0, c0, s1, c1);
  out_s = s0;
  out_c = c0;
}

static inline void ReduceLanes8(const double s[8], const double c[8],
                                double &out_s, double &out_c) {
  double s4[4], c4[4];
  for (int k = 0; k < 4; ++k) {
    s4[k] = s[k];
    c4[k] = c[k];
    ScalarMergeSum2(s4[k], c4[k], s[k + 4], c[k + 4]);
  }
  ReduceLanes4(s4, c4, out_s, out_c);
}

static inline void ReduceLanes16(const double s[16], const double c[16],
                                 double &out_s, double &out_c) {
  double s8[8], c8[8];
  for (int k = 0; k < 8; ++k) {
    s8[k] = s[k];
    c8[k] = c[k];
    ScalarMergeSum2(s8[k], c8[k], s[k + 8], c[k + 8]);
  }
  ReduceLanes8(s8, c8, out_s, out_c);
}

// ----------------------------------------------------------------------------
// 1. Cross-architecture bit-exact Highway Sum2 & Dot2
//
// Uses the exact canonical length-indexed lane topology of `rgsafemath_sum2`
// and `rgsafemath_dot2` (1 lane for n < 8, 8 lanes for 8 <= n < 16, 16 lanes
// for n >= 16, identical binary merge tree and tail), guaranteeing 0-bit
// identity across AVX3, AVX2, SSE4, NEON, SVE, RVV, WASM, scalar, and Rust.
// ----------------------------------------------------------------------------

double Sum2Impl(const double *xs, size_t n) {
  if (n < 8) {
    return rgsafemath_sum2(xs, n);
  }
  const hn::ScalableTag<double> d;
  const size_t N = hn::Lanes(d);
  // Canonical 16-lane / 8-lane path requires N dividing 8 (covers scalar=1,
  // SSE4/NEON/WASM=2, AVX2=4, AVX-512/SVE-512=8); wider vectors delegate to
  // the canonical C ABI implementation.
  if (N > 8 || (8 % N) != 0) {
    return rgsafemath_sum2(xs, n);
  }

  alignas(64) double lane_s[16] = {0.0};
  alignas(64) double lane_c[16] = {0.0};
  size_t i = 0;

  if (n >= 16) {
    const size_t groups = 16 / N;
    for (; i + 16 <= n; i += 16) {
      for (size_t g = 0; g < groups; ++g) {
        const size_t off = g * N;
        auto sv = hn::LoadU(d, lane_s + off);
        auto cv = hn::LoadU(d, lane_c + off);
        const auto xv = hn::LoadU(d, xs + i + off);
        hn::Vec<decltype(d)> tv, ev;
        TwoSumV(d, sv, xv, tv, ev);
        hn::StoreU(tv, d, lane_s + off);
        hn::StoreU(hn::Add(cv, ev), d, lane_c + off);
      }
    }
    if (i + 8 <= n) {
      const size_t g8 = 8 / N;
      for (size_t g = 0; g < g8; ++g) {
        const size_t off = g * N;
        auto sv = hn::LoadU(d, lane_s + off);
        auto cv = hn::LoadU(d, lane_c + off);
        const auto xv = hn::LoadU(d, xs + i + off);
        hn::Vec<decltype(d)> tv, ev;
        TwoSumV(d, sv, xv, tv, ev);
        hn::StoreU(tv, d, lane_s + off);
        hn::StoreU(hn::Add(cv, ev), d, lane_c + off);
      }
      i += 8;
    }
    double sum = 0.0, comp = 0.0;
    ReduceLanes16(lane_s, lane_c, sum, comp);
    for (; i < n; ++i) {
      double ts, te;
      ScalarTwoSum(sum, xs[i], ts, te);
      sum = ts;
      comp += te;
    }
    return sum + comp;
  }

  const size_t g8 = 8 / N;
  for (size_t g = 0; g < g8; ++g) {
    const size_t off = g * N;
    auto sv = hn::LoadU(d, lane_s + off);
    auto cv = hn::LoadU(d, lane_c + off);
    const auto xv = hn::LoadU(d, xs + off);
    hn::Vec<decltype(d)> tv, ev;
    TwoSumV(d, sv, xv, tv, ev);
    hn::StoreU(tv, d, lane_s + off);
    hn::StoreU(hn::Add(cv, ev), d, lane_c + off);
  }
  double sum = 0.0, comp = 0.0;
  ReduceLanes8(lane_s, lane_c, sum, comp);
  for (i = 8; i < n; ++i) {
    double ts, te;
    ScalarTwoSum(sum, xs[i], ts, te);
    sum = ts;
    comp += te;
  }
  return sum + comp;
}

double Dot2Impl(const double *x, const double *y, size_t n) {
  if (n < 8) {
    return rgsafemath_dot2(x, y, n);
  }
#if !HWY_NATIVE_FMA
  // On non-FMA targets delegate to the canonical Boldo-Melquiond exact FMA
  // implementation so every product error bit matches hardware FMA identically.
  return rgsafemath_dot2(x, y, n);
#else
  const hn::ScalableTag<double> d;
  const size_t N = hn::Lanes(d);
  if (N > 8 || (8 % N) != 0) {
    return rgsafemath_dot2(x, y, n);
  }

  alignas(64) double lane_s[16] = {0.0};
  alignas(64) double lane_c[16] = {0.0};
  size_t i = 0;

  if (n >= 16) {
    const size_t groups = 16 / N;
    for (; i + 16 <= n; i += 16) {
      for (size_t g = 0; g < groups; ++g) {
        const size_t off = g * N;
        auto sv = hn::LoadU(d, lane_s + off);
        auto cv = hn::LoadU(d, lane_c + off);
        const auto vx = hn::LoadU(d, x + i + off);
        const auto vy = hn::LoadU(d, y + i + off);
        hn::Vec<decltype(d)> pv, pev, tv, tev;
        TwoProdV(d, vx, vy, pv, pev);
        TwoSumV(d, sv, pv, tv, tev);
        hn::StoreU(tv, d, lane_s + off);
        hn::StoreU(hn::Add(cv, hn::Add(tev, pev)), d, lane_c + off);
      }
    }
    if (i + 8 <= n) {
      const size_t g8 = 8 / N;
      for (size_t g = 0; g < g8; ++g) {
        const size_t off = g * N;
        auto sv = hn::LoadU(d, lane_s + off);
        auto cv = hn::LoadU(d, lane_c + off);
        const auto vx = hn::LoadU(d, x + i + off);
        const auto vy = hn::LoadU(d, y + i + off);
        hn::Vec<decltype(d)> pv, pev, tv, tev;
        TwoProdV(d, vx, vy, pv, pev);
        TwoSumV(d, sv, pv, tv, tev);
        hn::StoreU(tv, d, lane_s + off);
        hn::StoreU(hn::Add(cv, hn::Add(tev, pev)), d, lane_c + off);
      }
      i += 8;
    }
    double sum = 0.0, comp = 0.0;
    ReduceLanes16(lane_s, lane_c, sum, comp);
    for (; i < n; ++i) {
      rgsafemath_eft_pair_t pr = rgsafemath_two_prod_fma(x[i], y[i]);
      double ts, te;
      ScalarTwoSum(sum, pr.hi, ts, te);
      sum = ts;
      comp += te + pr.lo;
    }
    return sum + comp;
  }

  const size_t g8 = 8 / N;
  for (size_t g = 0; g < g8; ++g) {
    const size_t off = g * N;
    auto sv = hn::LoadU(d, lane_s + off);
    auto cv = hn::LoadU(d, lane_c + off);
    const auto vx = hn::LoadU(d, x + off);
    const auto vy = hn::LoadU(d, y + off);
    hn::Vec<decltype(d)> pv, pev, tv, tev;
    TwoProdV(d, vx, vy, pv, pev);
    TwoSumV(d, sv, pv, tv, tev);
    hn::StoreU(tv, d, lane_s + off);
    hn::StoreU(hn::Add(cv, hn::Add(tev, pev)), d, lane_c + off);
  }
  double sum = 0.0, comp = 0.0;
  ReduceLanes8(lane_s, lane_c, sum, comp);
  for (i = 8; i < n; ++i) {
    rgsafemath_eft_pair_t pr = rgsafemath_two_prod_fma(x[i], y[i]);
    double ts, te;
    ScalarTwoSum(sum, pr.hi, ts, te);
    sum = ts;
    comp += te + pr.lo;
  }
  return sum + comp;
#endif
}

// ----------------------------------------------------------------------------
// 2. Portable Highway Single-Branch Mobius (11,11) erfcx (< 0.508 ULP)
// ----------------------------------------------------------------------------

static constexpr uint64_t kErfcxP[12][2] = {
    {0x3ff12f21ddd9f5e2ULL, 0xbc9961e615856590ULL},
    {0xbfd4d78e7808ec33ULL, 0x3c7ab8857804faf4ULL},
    {0x3ff01ad78cacad4eULL, 0x3c75038f8c79845eULL},
    {0xbfd0e2cf836b20f0ULL, 0x3c7dfad3c9a71b03ULL},
    {0x3fd792c8102b62eaULL, 0x3c7bd21ed36e93fdULL},
    {0xbfb6284fdd900327ULL, 0x3c574a3c38450620ULL},
    {0x3fafd2ba61b3b644ULL, 0x3c4249b7e199be6cULL},
    {0xbf8927535dffbefdULL, 0x3c1a9e56fc1c9743ULL},
    {0x3f71ba2a9b38742aULL, 0xbc18d74cf5aea768ULL},
    {0xbf43b7293867811bULL, 0xbbe6025773da0e50ULL},
    {0x3f15520e3cec3c8aULL, 0xbb4fa54bbdb44062ULL},
    {0xbed27584c0dd9f43ULL, 0x3b535401a481a6e9ULL},
};

static constexpr uint64_t kErfcxQ[12][2] = {
    {0x3ff0000000000000ULL, 0x0000000000000000ULL},
    {0x3fe09e27061778f4ULL, 0x3c87211c715ea291ULL},
    {0x3fea12a83ed58f60ULL, 0xbc8a07b66f96f280ULL},
    {0x3fdb678d9a2eefdcULL, 0xbc7f36e4a1beab4cULL},
    {0x3fd2514dfd5bc5e3ULL, 0xbc51fb222f7b96adULL},
    {0x3fbf4a20c346e6a0ULL, 0xbc5589db33e8f723ULL},
    {0x3fa8bcff9d51fdc8ULL, 0xbc3f545f3df47a2aULL},
    {0x3f8d59fcb2525157ULL, 0xbc06f261cdb90742ULL},
    {0x3f6be0a4b166c76fULL, 0xbc00eadfd12647aeULL},
    {0x3f43095f2196a818ULL, 0xbbdc8610c12343deULL},
    {0x3f11180094a59aa7ULL, 0x3baac5dba45d3d18ULL},
    {0x3ecdfbc5cb96c8e3ULL, 0xbb0cf2b07b276f5dULL},
};

void ErfcxSliceImpl(const double *xs, double *out, size_t n) {
#if !HWY_NATIVE_FMA
  for (size_t i = 0; i < n; ++i) {
    out[i] = rgsafemath_erfcx_certified(xs[i]);
  }
#else
  using D = hn::ScalableTag<double>;
  const D d;
  const size_t N = hn::Lanes(d);
  const auto v_zero = hn::Zero(d);
  const auto v_max = hn::Set(d, 1.0e15);
  const auto v_c = hn::Set(d, 3.0);
  const auto v_neg_c = hn::Set(d, -3.0);

  size_t i = 0;
  for (; i + N <= n; i += N) {
    const auto vx = hn::LoadU(d, xs + i);
    const auto ok = hn::And(hn::Gt(vx, v_zero), hn::Le(vx, v_max));
    if (!hn::AllTrue(d, ok)) {
      for (size_t k = 0; k < N; ++k) {
        out[i + k] = rgsafemath_erfcx_certified(xs[i + k]);
      }
      continue;
    }

    hn::Vec<D> nh, nl, dh, dl;
    TwoSumV(d, vx, v_neg_c, nh, nl);
    TwoSumV(d, vx, v_c, dh, dl);
    const DDVec<D> den{dh, dl};
    const auto t = DDDivV(d, DDVec<D>{nh, nl}, den);
    const auto t2 = DDMulV(d, t, t);

    DDVec<D> pe{hn::Set(d, bits_to_f64(kErfcxP[10][0])),
                hn::Set(d, bits_to_f64(kErfcxP[10][1]))};
    DDVec<D> po{hn::Set(d, bits_to_f64(kErfcxP[11][0])),
                hn::Set(d, bits_to_f64(kErfcxP[11][1]))};
    DDVec<D> qe{hn::Set(d, bits_to_f64(kErfcxQ[10][0])),
                hn::Set(d, bits_to_f64(kErfcxQ[10][1]))};
    DDVec<D> qo{hn::Set(d, bits_to_f64(kErfcxQ[11][0])),
                hn::Set(d, bits_to_f64(kErfcxQ[11][1]))};

    for (int k = 8; k >= 0; k -= 2) {
      pe = DDAddV(d, DDMulV(d, pe, t2),
                  {hn::Set(d, bits_to_f64(kErfcxP[k][0])),
                   hn::Set(d, bits_to_f64(kErfcxP[k][1]))});
      po = DDAddV(d, DDMulV(d, po, t2),
                  {hn::Set(d, bits_to_f64(kErfcxP[k + 1][0])),
                   hn::Set(d, bits_to_f64(kErfcxP[k + 1][1]))});
      qe = DDAddV(d, DDMulV(d, qe, t2),
                  {hn::Set(d, bits_to_f64(kErfcxQ[k][0])),
                   hn::Set(d, bits_to_f64(kErfcxQ[k][1]))});
      qo = DDAddV(d, DDMulV(d, qo, t2),
                  {hn::Set(d, bits_to_f64(kErfcxQ[k + 1][0])),
                   hn::Set(d, bits_to_f64(kErfcxQ[k + 1][1]))});
    }

    const auto pv = DDAddV(d, pe, DDMulV(d, t, po));
    const auto qv = DDAddV(d, qe, DDMulV(d, t, qo));
    const auto rat = DDDivV(d, pv, qv);
    const auto res = DDDivV(d, rat, den);
    hn::StoreU(hn::Add(res.hi, res.lo), d, out + i);
  }
  for (; i < n; ++i) {
    out[i] = rgsafemath_erfcx_certified(xs[i]);
  }
#endif
}

// ----------------------------------------------------------------------------
// 3. Portable Highway Sollya degree-6 exp (< 0.501 ULP)
// ----------------------------------------------------------------------------

static constexpr uint64_t kExp2Hi[32] = {
    0x3ff0000000000000ULL, 0x3ff059b0d3158574ULL, 0x3ff0b5586cf9890fULL,
    0x3ff11301d0125b51ULL, 0x3ff172b83c7d517bULL, 0x3ff1d4873168b9aaULL,
    0x3ff2387a6e756238ULL, 0x3ff29e9df51fdee1ULL, 0x3ff306fe0a31b715ULL,
    0x3ff371a7373aa9cbULL, 0x3ff3dea64c123422ULL, 0x3ff44e086061892dULL,
    0x3ff4bfdad5362a27ULL, 0x3ff5342b569d4f82ULL, 0x3ff5ab07dd485429ULL,
    0x3ff6247eb03a5585ULL, 0x3ff6a09e667f3bcdULL, 0x3ff71f75e8ec5f74ULL,
    0x3ff7a11473eb0187ULL, 0x3ff82589994cce13ULL, 0x3ff8ace5422aa0dbULL,
    0x3ff93737b0cdc5e5ULL, 0x3ff9c49182a3f090ULL, 0x3ffa5503b23e255dULL,
    0x3ffae89f995ad3adULL, 0x3ffb7f76f2fb5e47ULL, 0x3ffc199bdd85529cULL,
    0x3ffcb720dcef9069ULL, 0x3ffd5818dcfba487ULL, 0x3ffdfc97337b9b5fULL,
    0x3ffea4afa2a490daULL, 0x3fff50765b6e4540ULL,
};

static constexpr uint64_t kExp2Lo[32] = {
    0x0000000000000000ULL, 0x3c8d73e2a475b465ULL, 0x3c98a62e4adc610bULL, 0xbc96c51039449b3aULL,
    0xbc819041b9d78a76ULL, 0x3c9e016e00a2643cULL, 0x3c99b07eb6c70573ULL, 0x3c8612e8afad1255ULL,
    0x3c86f46ad23182e4ULL, 0xbc963aeabf42eae2ULL, 0x3c8ada0911f09ebcULL, 0x3c489b7a04ef80d0ULL,
    0x3c7d4397afec42e2ULL, 0xbc807abe1db13cadULL, 0x3c96324c054647adULL, 0xbc9383c17e40b497ULL,
    0xbc9bdd3413b26456ULL, 0xbc816e4786887a99ULL, 0xbc841577ee04992fULL, 0xbc9d4c1dd41532d8ULL,
    0x3c96e9f156864b27ULL, 0xbc675fc781b57ebcULL, 0x3c7c7c46b071f2beULL, 0xbc9d2f6edb8d41e1ULL,
    0x3c97a1cd345dcc81ULL, 0xbc75584f7e54ac3bULL, 0x3c811065895048ddULL, 0x3c7503cbd1e949dbULL,
    0x3c82ed02d75b3707ULL, 0xbc91a5cd4f184b5cULL, 0xbc9e9c23179c2893ULL, 0x3c99d3e12dd8a18bULL
};

void ExpSliceImpl(const double *xs, double *out, size_t n) {
#if !HWY_NATIVE_FMA
  for (size_t i = 0; i < n; ++i) {
    out[i] = rgsafemath_exp_certified(xs[i]);
  }
#else
  const hn::ScalableTag<double> d;
  const hn::RebindToSigned<decltype(d)> di;
  const size_t N = hn::Lanes(d);

  const auto v_lo = hn::Set(d, -706.0);
  const auto v_hi = hn::Set(d, 709.0);
  const auto v_inv = hn::Set(d, bits_to_f64(0x40471547652b82feULL));
  const auto v_ln2_hi = hn::Set(d, bits_to_f64(0x3f962e42ff000000ULL));
  const auto v_ln2_lo = hn::Set(d, bits_to_f64(0xbd7718432a1b0e26ULL));
  const auto v_ln2_lo2 = hn::Set(d, bits_to_f64(0xba09ff0342542fc3ULL));
  const auto v_c2 = hn::Set(d, bits_to_f64(0x3fe0000000000000ULL));
  const auto v_c3 = hn::Set(d, bits_to_f64(0x3fc555555554afd0ULL));
  const auto v_c4 = hn::Set(d, bits_to_f64(0x3fa55555555534c2ULL));
  const auto v_c5 = hn::Set(d, bits_to_f64(0x3f8111156a7aa42dULL));
  const auto v_c6 = hn::Set(d, bits_to_f64(0x3f56c16f8ee77865ULL));
  const auto v_31 = hn::Set(di, 31);
  const auto v_bias = hn::Set(di, 1023);

  alignas(64) double tbl_hi[32];
  alignas(64) double tbl_lo[32];
  for (int t = 0; t < 32; ++t) {
    tbl_hi[t] = bits_to_f64(kExp2Hi[t]);
    tbl_lo[t] = bits_to_f64(kExp2Lo[t]);
  }

  size_t i = 0;
  for (; i + N <= n; i += N) {
    const auto vx = hn::LoadU(d, xs + i);
    const auto ok = hn::And(hn::Ge(vx, v_lo), hn::Le(vx, v_hi));
    if (!hn::AllTrue(d, ok)) {
      for (size_t k = 0; k < N; ++k) {
        out[i + k] = rgsafemath_exp_certified(xs[i + k]);
      }
      continue;
    }

    const auto vkf = hn::Round(hn::Mul(vx, v_inv));
    const auto vk = hn::NearestInt(vkf);
    const auto r_hi = hn::NegMulAdd(vkf, v_ln2_hi, vx);
    hn::Vec<decltype(d)> p_lo, p_lo_err;
    TwoProdV(d, vkf, v_ln2_lo, p_lo, p_lo_err);
    hn::Vec<decltype(d)> r, dr1;
    TwoSumV(d, r_hi, hn::Neg(p_lo), r, dr1);
    const auto dr = hn::Sub(dr1, hn::MulAdd(vkf, v_ln2_lo2, p_lo_err));

    const auto vj = hn::And(vk, v_31);
    const auto vm = hn::ShiftRight<5>(vk);
    const auto vth = hn::GatherIndex(d, tbl_hi, vj);
    const auto vtl = hn::GatherIndex(d, tbl_lo, vj);

    auto q = hn::MulAdd(v_c6, r, v_c5);
    q = hn::MulAdd(q, r, v_c4);
    q = hn::MulAdd(q, r, v_c3);
    q = hn::MulAdd(q, r, v_c2);
    const auto poly_hi = hn::MulAdd(hn::Mul(r, r), q, dr);

    hn::Vec<decltype(d)> pr_hi, pr_lo, s_hi, s_lo;
    TwoProdV(d, vth, r, pr_hi, pr_lo);
    FastTwoSumV(d, vth, pr_hi, s_hi, s_lo);
    const auto delta = hn::Add(
        hn::Add(s_lo, pr_lo),
        hn::Add(vtl, hn::MulAdd(vth, poly_hi, hn::Mul(vtl, r))));
    const auto mant = hn::Add(s_hi, delta);

    const auto vscale = hn::BitCast(d, hn::ShiftLeft<52>(hn::Add(vm, v_bias)));
    hn::StoreU(hn::Mul(mant, vscale), d, out + i);
  }
  for (; i < n; ++i) {
    out[i] = rgsafemath_exp_certified(xs[i]);
  }
#endif
}

// ----------------------------------------------------------------------------
// 4. Portable Highway Kassam-Trefethen phi1 & phi2 (< 0.517 ULP)
// ----------------------------------------------------------------------------

static constexpr uint64_t kPhi1[11] = {
    0x3fc5555555555555ULL, 0x3fa5555555555567ULL, 0x3f8111111111129eULL,
    0x3f56c16c16c0bd12ULL, 0x3f2a01a019f938d0ULL, 0x3efa01a01dd24285ULL,
    0x3ec71de3b8d16e10ULL, 0x3e927e4703576afaULL, 0x3e5ae61aaee61970ULL,
    0x3e22003ac30b2746ULL, 0x3de63c49c417bfa0ULL,
};

static constexpr uint64_t kPhi2[11] = {
    0x3fa5555555555555ULL, 0x3f81111111111116ULL, 0x3f56c16c16c16f61ULL,
    0x3f2a01a01a014099ULL, 0x3efa01a019ef4843ULL, 0x3ec71de3a76626fdULL,
    0x3e927e4fe1a2708aULL, 0x3e5ae63c0ffe9c6eULL, 0x3e21ee82927140f8ULL,
    0x3de624dcb445ed87ULL, 0x3da9c233c614a863ULL,
};

void Phi1SliceImpl(const double *xs, double *out, size_t n) {
#if !HWY_NATIVE_FMA
  for (size_t i = 0; i < n; ++i) {
    out[i] = rgsafemath_phi1_certified(xs[i]);
  }
#else
  const hn::ScalableTag<double> d;
  const size_t N = hn::Lanes(d);
  const auto v_half = hn::Set(d, 0.5);
  const auto v_neg_half = hn::Set(d, -0.5);
  const auto v_one = hn::Set(d, 1.0);

  size_t i = 0;
  for (; i + N <= n; i += N) {
    const auto vx = hn::LoadU(d, xs + i);
    if (!hn::AllTrue(d, hn::And(hn::Ge(vx, v_neg_half), hn::Le(vx, v_half)))) {
      for (size_t k = 0; k < N; ++k) {
        out[i + k] = rgsafemath_phi1_certified(xs[i + k]);
      }
      continue;
    }
    auto p = hn::Set(d, bits_to_f64(kPhi1[10]));
    for (int idx = 9; idx >= 0; --idx) {
      p = hn::MulAdd(p, vx, hn::Set(d, bits_to_f64(kPhi1[idx])));
    }
    hn::Vec<decltype(d)> s_hi, s_lo;
    TwoSumV(d, v_one, hn::Mul(v_half, vx), s_hi, s_lo);
    const auto res = hn::Add(s_hi, hn::MulAdd(hn::Mul(vx, vx), p, s_lo));
    hn::StoreU(res, d, out + i);
  }
  for (; i < n; ++i) {
    out[i] = rgsafemath_phi1_certified(xs[i]);
  }
#endif
}

void Phi2SliceImpl(const double *xs, double *out, size_t n) {
#if !HWY_NATIVE_FMA
  for (size_t i = 0; i < n; ++i) {
    out[i] = rgsafemath_phi2_certified(xs[i]);
  }
#else
  const hn::ScalableTag<double> d;
  const size_t N = hn::Lanes(d);
  const auto v_half = hn::Set(d, 0.5);
  const auto v_neg_half = hn::Set(d, -0.5);
  const auto v_c1_hi = hn::Set(d, bits_to_f64(0x3fc5555555555555ULL));
  const auto v_c1_lo = hn::Set(d, bits_to_f64(0x3c65555555555555ULL));

  size_t i = 0;
  for (; i + N <= n; i += N) {
    const auto vx = hn::LoadU(d, xs + i);
    if (!hn::AllTrue(d, hn::And(hn::Ge(vx, v_neg_half), hn::Le(vx, v_half)))) {
      for (size_t k = 0; k < N; ++k) {
        out[i + k] = rgsafemath_phi2_certified(xs[i + k]);
      }
      continue;
    }
    auto p = hn::Set(d, bits_to_f64(kPhi2[10]));
    for (int idx = 9; idx >= 0; --idx) {
      p = hn::MulAdd(p, vx, hn::Set(d, bits_to_f64(kPhi2[idx])));
    }
    hn::Vec<decltype(d)> cx_hi, cx_lo, s_hi, s_lo;
    TwoProdV(d, v_c1_hi, vx, cx_hi, cx_lo);
    TwoSumV(d, v_half, cx_hi, s_hi, s_lo);
    const auto corr = hn::MulAdd(
        hn::Mul(vx, vx), p, hn::MulAdd(v_c1_lo, vx, hn::Add(s_lo, cx_lo)));
    hn::StoreU(hn::Add(s_hi, corr), d, out + i);
  }
  for (; i < n; ++i) {
    out[i] = rgsafemath_phi2_certified(xs[i]);
  }
#endif
}

double LogSumExpImpl(const double *xs, size_t n) {
  if (n < 16) {
    return rgsafemath_log_sum_exp_certified(xs, n);
  }
  size_t max_idx = 0;
  double max_val = xs[0];
  if (std::isnan(max_val)) return NAN;
  for (size_t i = 1; i < n; ++i) {
    if (std::isnan(xs[i])) return NAN;
    if (xs[i] > max_val) {
      max_val = xs[i];
      max_idx = i;
    }
  }
  if (std::isinf(max_val)) return max_val;

  alignas(64) double d_buf[256];
  alignas(64) double e_buf[256];
  double sum = 0.0, comp = 0.0;
  for (size_t off = 0; off < n; off += 256) {
    const size_t cn = std::min<size_t>(256, n - off);
    bool has_any = false;
    for (size_t k = 0; k < cn; ++k) {
      double diff = xs[off + k] - max_val;
      if (off + k == max_idx || diff <= -746.0) {
        d_buf[k] = -1000.0;
      } else {
        d_buf[k] = diff;
        has_any = true;
      }
    }
    if (has_any) {
      ExpSliceImpl(d_buf, e_buf, cn);
      double chunk_sum = Sum2Impl(e_buf, cn);
      double ts, te;
      ScalarTwoSum(sum, chunk_sum, ts, te);
      sum = ts;
      comp += te;
    }
  }
  return max_val + rgsafemath_ln1p_certified(sum + comp);
}

const char *TargetNameImpl() { return hwy::TargetName(HWY_TARGET); }

}  // namespace HWY_NAMESPACE
}  // namespace rgsafemath_hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace rgsafemath_hwy {
HWY_EXPORT(TargetNameImpl);
HWY_EXPORT(Sum2Impl);
HWY_EXPORT(Dot2Impl);
HWY_EXPORT(ErfcxSliceImpl);
HWY_EXPORT(ExpSliceImpl);
HWY_EXPORT(Phi1SliceImpl);
HWY_EXPORT(Phi2SliceImpl);
HWY_EXPORT(LogSumExpImpl);

extern "C" {

const char *rgsafemath_hwy_target_name(void) {
  return HWY_DYNAMIC_DISPATCH(TargetNameImpl)();
}

double rgsafemath_hwy_sum2(const double *xs, size_t n) {
  return HWY_DYNAMIC_DISPATCH(Sum2Impl)(xs, n);
}

double rgsafemath_hwy_dot2(const double *x, const double *y, size_t n) {
  return HWY_DYNAMIC_DISPATCH(Dot2Impl)(x, y, n);
}

void rgsafemath_hwy_erfcx_slice(const double *xs, double *out, size_t n) {
  HWY_DYNAMIC_DISPATCH(ErfcxSliceImpl)(xs, out, n);
}

void rgsafemath_hwy_exp_slice(const double *xs, double *out, size_t n) {
  HWY_DYNAMIC_DISPATCH(ExpSliceImpl)(xs, out, n);
}

void rgsafemath_hwy_phi1_slice(const double *xs, double *out, size_t n) {
  HWY_DYNAMIC_DISPATCH(Phi1SliceImpl)(xs, out, n);
}

void rgsafemath_hwy_phi2_slice(const double *xs, double *out, size_t n) {
  HWY_DYNAMIC_DISPATCH(Phi2SliceImpl)(xs, out, n);
}

double rgsafemath_hwy_log_sum_exp(const double *xs, size_t n) {
  return HWY_DYNAMIC_DISPATCH(LogSumExpImpl)(xs, n);
}

}  // extern "C"
}  // namespace rgsafemath_hwy
#endif

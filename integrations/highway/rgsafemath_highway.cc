// MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Portable Google Highway multi-ISA SIMD kernels for rgsafemath.
// Compile with `-ffp-contract=off -O3` and link with `-lhwy -lrgsafemath`.
// Highway compiles this file once per vector target and picks one at run time. Every
// target returns the bits of the C ABI function of the same name.
//
// SVE and RVV vectors have no size at compile time, so they cannot be members of a
// struct or elements of an array. A double-double is therefore two separate vectors.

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

// Only a native-FMA target calls this conversion.
// A baseline target would otherwise reject it as an unneeded internal declaration.
#if HWY_NATIVE_FMA
static inline double bits_to_f64(uint64_t b) {
  double d;
  std::memcpy(&d, &b, sizeof(d));
  return d;
}
#endif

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
HWY_INLINE void TwoProdV([[maybe_unused]] D d, hn::Vec<D> a, hn::Vec<D> b,
                         hn::Vec<D> &p, hn::Vec<D> &e) {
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

// hi + lo = a + b.
template <class D>
HWY_INLINE void DDAddV(D d, hn::Vec<D> a_hi, hn::Vec<D> a_lo, hn::Vec<D> b_hi,
                       hn::Vec<D> b_lo, hn::Vec<D> &hi, hn::Vec<D> &lo) {
  hn::Vec<D> s, e;
  TwoSumV(d, a_hi, b_hi, s, e);
  FastTwoSumV(d, s, hn::Add(e, hn::Add(a_lo, b_lo)), hi, lo);
}

// hi + lo = a * b.
template <class D>
HWY_INLINE void DDMulV(D d, hn::Vec<D> a_hi, hn::Vec<D> a_lo, hn::Vec<D> b_hi,
                       hn::Vec<D> b_lo, hn::Vec<D> &hi, hn::Vec<D> &lo) {
  hn::Vec<D> p, e;
  TwoProdV(d, a_hi, b_hi, p, e);
  const auto cross = hn::MulAdd(a_hi, b_lo, hn::Mul(a_lo, b_hi));
  FastTwoSumV(d, p, hn::Add(e, cross), hi, lo);
}

// hi + lo = a / b.
template <class D>
HWY_INLINE void DDDivV(D d, hn::Vec<D> a_hi, hn::Vec<D> a_lo, hn::Vec<D> b_hi,
                       hn::Vec<D> b_lo, hn::Vec<D> &hi, hn::Vec<D> &lo) {
  const auto q1 = hn::Div(a_hi, b_hi);
  hn::Vec<D> p_hi, p_lo;
  TwoProdV(d, q1, b_hi, p_hi, p_lo);
  hn::Vec<D> r_hi, r_lo;
  TwoSumV(d, a_hi, hn::Neg(p_hi), r_hi, r_lo);
  const auto r = hn::Add(
      r_hi, hn::Sub(hn::Add(hn::Sub(r_lo, p_lo), a_lo), hn::Mul(q1, b_lo)));
  const auto q2 = hn::Div(r, b_hi);
  FastTwoSumV(d, q1, q2, hi, lo);
}

// One Horner step in double-double: (hi + lo) = (hi + lo) * y + c.
// Only a native-FMA target instantiates it, and its body calls bits_to_f64.
#if HWY_NATIVE_FMA
template <class D>
HWY_INLINE void DDHornerV(D d, hn::Vec<D> y_hi, hn::Vec<D> y_lo,
                          const uint64_t c[2], hn::Vec<D> &hi, hn::Vec<D> &lo) {
  hn::Vec<D> p_hi, p_lo;
  DDMulV(d, hi, lo, y_hi, y_lo, p_hi, p_lo);
  DDAddV(d, p_hi, p_lo, hn::Set(d, bits_to_f64(c[0])),
         hn::Set(d, bits_to_f64(c[1])), hi, lo);
}
#endif

static inline void ScalarTwoSum(double a, double b, double &s, double &e) {
  s = a + b;
  double bb = s - a;
  e = (a - (s - bb)) + (b - bb);
}

// `sum + comp`. Where a term or a running sum overflowed, the C ABI function returns the exact
// sum, rounded once.
static inline double FinishSum(double sum, double comp, const double *xs, size_t n) {
  const double value = sum + comp;
  return std::isfinite(value) ? value : rgsafemath_sum2(xs, n);
}

// Dot2Impl calls this only on a native-FMA target.
#if HWY_NATIVE_FMA
static inline double FinishDot(double sum, double comp, const double *x, const double *y,
                               size_t n) {
  const double value = sum + comp;
  return std::isfinite(value) ? value : rgsafemath_dot2(x, y, n);
}
#endif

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
// 1. Sum2 and Dot2
//
// The lane layout of `rgsafemath_sum2` and `rgsafemath_dot2`, whatever the vector
// length: 1 lane for n < 8, 8 lanes for 8 <= n < 16, 16 lanes for n >= 16, then the
// same binary merge tree and tail. The result therefore does not depend on the target.
// ----------------------------------------------------------------------------

double Sum2Impl(const double *xs, size_t n) {
  if (n < 8) {
    return rgsafemath_sum2(xs, n);
  }
  const hn::ScalableTag<double> d;
  const size_t N = hn::Lanes(d);
  // The layout needs N to divide 8, which holds up to 512-bit vectors. Wider ones
  // (SVE, RVV) use the C ABI function.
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
    return FinishSum(sum, comp, xs, n);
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
  return FinishSum(sum, comp, xs, n);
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
    return FinishDot(sum, comp, x, y, n);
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
  return FinishDot(sum, comp, x, y, n);
#endif
}

// ----------------------------------------------------------------------------
// 2. erfcx: one Mobius (11,11) rational, with the bits of rgsafemath_erfcx_slice
// ----------------------------------------------------------------------------

// Only a native-FMA target reads these coefficients.
// A baseline target would otherwise reject the tables as unused constants.
#if HWY_NATIVE_FMA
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
#endif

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
    hn::Vec<D> t_hi, t_lo, y_hi, y_lo;
    DDDivV(d, nh, nl, dh, dl, t_hi, t_lo);
    DDMulV(d, t_hi, t_lo, t_hi, t_lo, y_hi, y_lo);

    // Even and odd parts of P and Q in y = t^2.
    auto pe_hi = hn::Set(d, bits_to_f64(kErfcxP[10][0]));
    auto pe_lo = hn::Set(d, bits_to_f64(kErfcxP[10][1]));
    auto po_hi = hn::Set(d, bits_to_f64(kErfcxP[11][0]));
    auto po_lo = hn::Set(d, bits_to_f64(kErfcxP[11][1]));
    auto qe_hi = hn::Set(d, bits_to_f64(kErfcxQ[10][0]));
    auto qe_lo = hn::Set(d, bits_to_f64(kErfcxQ[10][1]));
    auto qo_hi = hn::Set(d, bits_to_f64(kErfcxQ[11][0]));
    auto qo_lo = hn::Set(d, bits_to_f64(kErfcxQ[11][1]));
    for (int k = 8; k >= 0; k -= 2) {
      DDHornerV(d, y_hi, y_lo, kErfcxP[k], pe_hi, pe_lo);
      DDHornerV(d, y_hi, y_lo, kErfcxP[k + 1], po_hi, po_lo);
      DDHornerV(d, y_hi, y_lo, kErfcxQ[k], qe_hi, qe_lo);
      DDHornerV(d, y_hi, y_lo, kErfcxQ[k + 1], qo_hi, qo_lo);
    }

    // P(t) / Q(t) / (x + 3).
    hn::Vec<D> m_hi, m_lo, p_hi, p_lo, q_hi, q_lo, r_hi, r_lo;
    DDMulV(d, t_hi, t_lo, po_hi, po_lo, m_hi, m_lo);
    DDAddV(d, pe_hi, pe_lo, m_hi, m_lo, p_hi, p_lo);
    DDMulV(d, t_hi, t_lo, qo_hi, qo_lo, m_hi, m_lo);
    DDAddV(d, qe_hi, qe_lo, m_hi, m_lo, q_hi, q_lo);
    DDDivV(d, p_hi, p_lo, q_hi, q_lo, r_hi, r_lo);
    DDDivV(d, r_hi, r_lo, dh, dl, r_hi, r_lo);
    hn::StoreU(hn::Add(r_hi, r_lo), d, out + i);
  }
  for (; i < n; ++i) {
    out[i] = rgsafemath_erfcx_certified(xs[i]);
  }
#endif
}

// ----------------------------------------------------------------------------
// 3. exp: 32-entry table, degree-7 polynomial, and midpoint guard, with the
//    bits of rgsafemath_exp_slice
// ----------------------------------------------------------------------------

// Only a native-FMA target reads these table bits.
#if HWY_NATIVE_FMA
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
#endif

void ExpSliceImpl(const double *xs, double *out, size_t n) {
#if !HWY_NATIVE_FMA
  for (size_t i = 0; i < n; ++i) {
    out[i] = rgsafemath_exp_certified(xs[i]);
  }
#else
  const hn::ScalableTag<double> d;
  const hn::RebindToSigned<decltype(d)> di;
  const hn::RebindToUnsigned<decltype(d)> du;
  const size_t N = hn::Lanes(d);

  const auto v_lo = hn::Set(d, -706.0);
  const auto v_hi = hn::Set(d, 709.0);
  const auto v_inv = hn::Set(d, bits_to_f64(0x40471547652b82feULL));
  const auto v_ln2_hi = hn::Set(d, bits_to_f64(0x3f962e42ff000000ULL));
  const auto v_ln2_lo = hn::Set(d, bits_to_f64(0xbd7718432a1b0e26ULL));
  const auto v_ln2_lo2 = hn::Set(d, bits_to_f64(0xba09ff0342542fc3ULL));
  const auto v_half = hn::Set(d, 0.5);
  const auto v_c3 = hn::Set(d, bits_to_f64(0x3fc5555555555555ULL));
  const auto v_c4 = hn::Set(d, bits_to_f64(0x3fa555555554f078ULL));
  const auto v_c5 = hn::Set(d, bits_to_f64(0x3f81111111130864ULL));
  const auto v_c6 = hn::Set(d, bits_to_f64(0x3f56c170c64fd0a9ULL));
  const auto v_c7 = hn::Set(d, bits_to_f64(0x3f2a0197cad13036ULL));
  const auto v_eps = hn::Set(d, bits_to_f64(0x3c00000000000000ULL));
  const auto v_magic = hn::Set(d, 6755399441055744.0);  // 2^52 + 2^51
  const auto v_31 = hn::Set(di, 31);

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

    const auto vt = hn::MulAdd(vx, v_inv, v_magic);
    const auto vkf = hn::Sub(vt, v_magic);
    const auto r_hi = hn::NegMulAdd(vkf, v_ln2_hi, vx);
    const auto r = hn::NegMulAdd(vkf, v_ln2_lo, r_hi);
    const auto dr = hn::NegMulAdd(
        vkf, v_ln2_lo2, hn::NegMulAdd(vkf, v_ln2_lo, hn::Sub(r_hi, r)));

    const auto rr = hn::Mul(r, r);
    const auto q76 = hn::MulAdd(v_c7, r, v_c6);
    const auto q54 = hn::MulAdd(v_c5, r, v_c4);
    const auto q = hn::MulAdd(hn::MulAdd(q76, rr, q54), r, v_c3);
    const auto poly_hi = hn::MulAdd(rr, hn::MulAdd(q, r, v_half), dr);

    const auto word_i = hn::BitCast(di, vt);
    const auto vj = hn::And(word_i, v_31);
    const auto vth = hn::GatherIndex(d, tbl_hi, vj);
    const auto vtl = hn::GatherIndex(d, tbl_lo, vj);

    const auto hi = hn::MulAdd(vth, r, vth);
    const auto s_lo = hn::MulAdd(vth, r, hn::Sub(vth, hi));
    const auto lo = hn::Add(
        s_lo, hn::MulAdd(vth, poly_hi, hn::MulAdd(vtl, r, vtl)));
    const auto left = hn::Add(hi, hn::Sub(lo, v_eps));
    const auto right = hn::Add(hi, hn::Add(lo, v_eps));
    if (!hn::AllTrue(d, hn::Eq(left, right))) {
      for (size_t k = 0; k < N; ++k) {
        out[i + k] = rgsafemath_exp_certified(xs[i + k]);
      }
      continue;
    }

    const auto word_u = hn::BitCast(du, vt);
    const auto vpower = hn::ShiftLeft<52>(hn::ShiftRight<5>(word_u));
    const auto vy = hn::BitCast(d, hn::Add(hn::BitCast(du, left), vpower));
    hn::StoreU(vy, d, out + i);
  }
  for (; i < n; ++i) {
    out[i] = rgsafemath_exp_certified(xs[i]);
  }
#endif
}

// ----------------------------------------------------------------------------
// 4. phi1 and phi2, with the bits of rgsafemath_phi1_slice and
//    rgsafemath_phi2_slice
// ----------------------------------------------------------------------------

// c0 + c1 x + c2 x^2 + x^3 P(x). The constants and the operations are those of
// phi_small in special.rs, so both return the same bits.
struct PhiCoefficients {
  uint64_t c0, c1, c1_lo, c2;
  uint64_t tail[10];
};

static constexpr PhiCoefficients kPhi1 = {
    0x3ff0000000000000ULL,  // 1
    0x3fe0000000000000ULL,  // 1/2
    0x8000000000000000ULL,  // -0
    0x3fc5555555555555ULL,  // 1/6
    {0x3fa555555555558dULL, 0x3f81111111111119ULL, 0x3f56c16c16c00b4eULL,
     0x3f2a01a01a03df8aULL, 0x3efa01a01fddd605ULL, 0x3ec71de39f02fc3bULL,
     0x3e927e449f2bf751ULL, 0x3e5ae64f021f01d5ULL, 0x3e22022a76ac1df8ULL,
     0x3de6164fa40a086bULL},
};

static constexpr PhiCoefficients kPhi2 = {
    0x3fe0000000000000ULL,  // 1/2
    0x3fc5555555555555ULL,  // 1/6
    0x3c65555555555555ULL,  // 1/6, low part
    0x3fa5555555555555ULL,  // 1/24
    {0x3f8111111111111dULL, 0x3f56c16c16c16d6cULL, 0x3f2a01a01a00f95aULL,
     0x3efa01a019fdd0aeULL, 0x3ec71de3a841418aULL, 0x3e927e4fbcd0cec0ULL,
     0x3e5ae63a020660f6ULL, 0x3e21eecff24b6bb5ULL, 0x3de6268e292a20f8ULL,
     0x3da94e88489d46d2ULL},
};

// s = x y + c rounded once, and the rounded value of x y + c - s. Requires
// |x y| <= |c| / 2, which makes c - s exact.
template <class D>
HWY_INLINE void FmaWithErrorV(D /*d*/, hn::Vec<D> x, hn::Vec<D> y,
                              hn::Vec<D> c, hn::Vec<D> &s, hn::Vec<D> &e) {
  s = hn::MulAdd(x, y, c);
  e = hn::MulAdd(x, y, hn::Sub(c, s));
}

// Only a native-FMA target instantiates these helpers, and both call bits_to_f64.
#if HWY_NATIVE_FMA
// c[0] + c[2] y + ... + c[8] y^4.
template <class D>
HWY_INLINE hn::Vec<D> EverySecondV(D d, hn::Vec<D> y, const uint64_t *c) {
  auto p = hn::Set(d, bits_to_f64(c[8]));
  for (int i = 6; i >= 0; i -= 2) {
    p = hn::MulAdd(p, y, hn::Set(d, bits_to_f64(c[i])));
  }
  return p;
}

// For |x| <= 1/2.
template <class D>
HWY_INLINE hn::Vec<D> PhiSmallV(D d, hn::Vec<D> x, const PhiCoefficients &k) {
  const auto x2 = hn::Mul(x, x);
  const auto p = hn::MulAdd(EverySecondV(d, x2, k.tail + 1), x,
                            EverySecondV(d, x2, k.tail));
  hn::Vec<D> s, s_err, r, r_err;
  FmaWithErrorV(d, x, hn::Set(d, bits_to_f64(k.c2)),
                hn::Set(d, bits_to_f64(k.c1)), s, s_err);
  FmaWithErrorV(d, x, s, hn::Set(d, bits_to_f64(k.c0)), r, r_err);
  const auto s_lo =
      hn::MulAdd(x2, p, hn::Add(s_err, hn::Set(d, bits_to_f64(k.c1_lo))));
  return hn::Add(r, hn::MulAdd(x, s_lo, r_err));
}
#endif

// A vector with an element outside [-1/2, 1/2] goes to `scalar`, element by
// element.
HWY_INLINE void PhiSlice(const double *xs, double *out, size_t n,
                         const PhiCoefficients &k, double (*scalar)(double)) {
  size_t i = 0;
#if HWY_NATIVE_FMA
  using D = hn::ScalableTag<double>;
  const D d;
  const size_t N = hn::Lanes(d);
  const auto half = hn::Set(d, 0.5);
  for (; i + N <= n; i += N) {
    const auto x = hn::LoadU(d, xs + i);
    if (hn::AllTrue(d, hn::Le(hn::Abs(x), half))) {
      hn::StoreU(PhiSmallV(d, x, k), d, out + i);
    } else {
      for (size_t j = i; j < i + N; ++j) {
        out[j] = scalar(xs[j]);
      }
    }
  }
#else
  (void)k;
#endif
  for (; i < n; ++i) {
    out[i] = scalar(xs[i]);
  }
}

void Phi1SliceImpl(const double *xs, double *out, size_t n) {
  PhiSlice(xs, out, n, kPhi1, rgsafemath_phi1_certified);
}

void Phi2SliceImpl(const double *xs, double *out, size_t n) {
  PhiSlice(xs, out, n, kPhi2, rgsafemath_phi2_certified);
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

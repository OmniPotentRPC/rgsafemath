// SPDX-License-Identifier: MIT
// One nearest table sum for the binary64 word. The integer between
// the two roundings can be off by one, so it stays private.
#pragma once

#include "guarded.hpp"
#include "q112_recovery.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSM_WORD187_INLINE __host__ __device__ __forceinline__
#else
#define RGSM_WORD187_INLINE inline
#endif

namespace rgsm::word187 {
namespace detail {
// The cut enumeration applies to this specific set of moduli.
constexpr bool certified() {
  constexpr int source[] = {256, 243, 251, 241, 239, 233, 229, 227,
                            223, 211, 199, 197, 193, 191, 181, 179,
                            173, 169, 167, 163, 157, 151, 149, 139};
  if (sizeof(source) != sizeof(q112::moduli))
    return false;
  for (int j = 0; j < 24; ++j)
    if (source[j] != q112::moduli[j])
      return false;
  return true;
}
static_assert(certified(),
              "the 187-bit rounding proof requires the 24 byte moduli");

constexpr int size() {
  int n = 0;
  for (int m : q112::moduli)
    n += m / 2 + 1;
  return n;
}
class Rounding {
protected:
  using U = q112::u128;
  using Word = q112::u64;
  using Wide = q112::Wide;
  static constexpr int top = 187 - 128;
  static constexpr Word mask = (Word(1) << top) - 1;
  struct Entry {
    Word lo, mid, high;
  };
  Wide p_, half_;

  // The first two base-2^64 digits after the high 59 bits. The last
  // division rounds, with no tie since m is odd or divides 2^59.
  static Entry make_entry(int c, int m, int inverse, int *d = nullptr) {
    U a = U(c * inverse % m) << top;
    Word high = Word(a / m);
    a = (a % m) << 64;
    Word mid = Word(a / m);
    a = (a % m) << 64;
    const Word lo = Word((a + m / 2) / m);
    if (d)
      *d = int(__int128(a) - __int128(U(lo) * m));
    return {lo, mid, high};
  }
  RGSM_WORD187_INLINE static void add_product(Wide &z, U a, U b) {
    const Wide x = q112::multiply(a, b);
    z = q112::add(z, x.lo);
    z.hi += x.hi;
  }
  RGSM_WORD187_INLINE q112::Integer intermediate(U low, Word high) const {
    // z holds the product above bit 127. Retain the lower 128 bits
    // for the sticky bit when rounding the product divided by 2^187.
    high &= mask;
    const Wide x = q112::multiply(low, p_.lo);
    Wide z{x.hi, p_.hi * high};
    add_product(z, low, p_.hi);
    add_product(z, p_.lo, high);
    Wide n{(z.lo >> top) | (z.hi << (128 - top)), z.hi >> top};
    constexpr Word guard = Word(1) << (top - 1);
    if ((z.lo & guard) && (x.lo || (z.lo & (guard - 1)) || (n.lo & 1)))
      n = q112::add(n, 1);
    // Center in (-P/2,P/2], also when the rounded fraction gives P.
    const bool neg = n.hi > half_.hi || (n.hi == half_.hi && n.lo > half_.lo);
    if (neg)
      n = q112::subtract(p_, n);
    return {{Word(n.lo), Word(n.lo >> 64), Word(n.hi)}, neg && (n.lo || n.hi)};
  }

  Rounding() {
    U x = 1, y = 1;
    for (int i = 0; i < 24; ++i) {
      const int m = q112::moduli[i];
      if (i < 12)
        x *= m;
      else
        y *= m;
    }
    p_ = q112::multiply(x, y);
    half_ = {(p_.lo >> 1) | (p_.hi << 127), p_.hi >> 1};
  }
  static int inverse(int i, int m) {
    int a = 1;
    for (int j = 0; j < 24; ++j)
      if (i != j)
        a = a * q112::moduli[j] % m;
    int w = 1;
    while (w < m && w * a % m != 1)
      ++w;
    if (w == m)
      throw std::logic_error("non-coprime moduli");
    return w;
  }
};
} // namespace detail

class Table : private detail::Rounding {
  struct Index {
    int m, start;
  };
  Index index_[24];
  Entry data_[detail::size()];

public:
  static constexpr int entries = detail::size();
  Table() {
    int next = 0;
    for (int i = 0; i < 24; ++i) {
      const int m = q112::moduli[i], w = inverse(i, m);
      index_[i] = {m, next};
      for (int c = 0; c <= m / 2; ++c)
        data_[next++] = make_entry(c, m, w);
    }
  }

  // c contains 24 centered residues in q112 order. On invalid input
  // leave bits unchanged. The owning table is copied to a device once.
  RGSM_WORD187_INLINE bool try_rounded_bits(const int *c, int shift,
                                            Word &bits) const {
    if (!c)
      return false;
    U low = 0;
    Word high = 0;
    for (int i = 0; i < 24; ++i) {
      const int m = index_[i].m, v = c[i];
      if (v < -m / 2 || v >= m - m / 2)
        return false;
      const Entry e = data_[index_[i].start + (v < 0 ? -v : v)];
      const U a = (U(e.mid) << 64) | e.lo;
      if (v < 0) {
        high -= e.high + (low < a);
        low -= a;
      } else {
        low += a;
        high += e.high + (low < a);
      }
    }
    bits = q112::rounded_bits(intermediate(low, high), shift);
    return true;
  }
  Word rounded_bits(const int *c, int shift) const {
    Word bits;
    if (!try_rounded_bits(c, shift, bits))
      throw std::out_of_range("expected centered residues");
    return bits;
  }
};

// Generate the very same terms without addressing a table by residue.
// The two low limbs accumulate independently, delaying carries to the
// end. Each sum is below 2^78. The top limb wraps modulo 2^64.
class Coefficients : private detail::Rounding {
  Entry weight_[24];
  Entry bias_{};
  std::int16_t tail_[24];
  std::uint16_t m_[24];

public:
  Coefficients() {
    Wide bias{};
    for (int i = 0; i < 24; ++i) {
      int d;
      const int m = m_[i] = q112::moduli[i];
      Entry e = make_entry(1, m, inverse(i, m), &d);
      weight_[i] = e;
      tail_[i] = guarded::encode(d, m);
      // Offset the residue by 128 and the small correction by 64.
      const U low = (U(e.mid) << 64) | e.lo;
      bias = q112::subtract(bias,
                            {(low << 7) + 64, (U(e.high) << 7) | (low >> 121)});
    }
    bias_ = {Word(bias.lo), Word(bias.lo >> 64), Word(bias.hi)};
  }

  RGSM_WORD187_INLINE bool try_rounded_bits(const int *c, int shift,
                                            Word &bits) const {
    if (!c)
      return false;
    U x = bias_.lo, y = bias_.mid;
    Word z = bias_.high;
    for (int i = 0; i < 24; ++i) {
      int m = m_[i], v = c[i];
      if (v < -m / 2 || v >= m - m / 2)
        return false;
      const Word a = Word(v + 128);
      const Entry e = weight_[i];
      x += U(a) * e.lo + guarded::biased(v, tail_[i]);
      y += U(a) * e.mid;
      z += a * e.high;
    }
    y += x >> 64;
    z += Word(y >> 64);
    bits = q112::rounded_bits(intermediate(Word(x) | (y << 64), z), shift);
    return true;
  }
  Word rounded_bits(const int *c, int shift) const {
    Word bits;
    if (!try_rounded_bits(c, shift, bits))
      throw std::out_of_range("expected centered residues");
    return bits;
  }
};
} // namespace rgsm::word187
#undef RGSM_WORD187_INLINE

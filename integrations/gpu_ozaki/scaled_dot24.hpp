// SPDX-License-Identifier: MIT
// Host packing and correct rounding for dot products on 24 byte channels.
#pragma once

#include "repair24.hpp"
#include "update24.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rgsm::round24 {
namespace detail {
using Accumulator = rgsafemath::ExactAccumulator<2>;

inline u64 encoding(double x) {
  u64 word;
  std::memcpy(&word, &x, sizeof word);
  return word;
}

// The exact squared norm is an integer times 2^-2148. Inspecting
// that integer avoids both square-root rounding and range exceptions.
inline int scale(Accumulator &square) {
  square.normalize();
  for (int j = Accumulator::kLimbs - 1; j >= 0; --j) {
    const u64 limb = square.limbs()[j];
    if (limb)
      return 88 + Accumulator::kOrigin / 2 -
             (32 * j + 63 - __builtin_clzll(limb)) / 2;
  }
  return 0;
}

// Return the magnitude of the nearest integer to x * 2^power. The
// scaled norm is below 2^89. Do not form a scaled floating-point
// number, since a tiny component may be below the subnormal range.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline u128 quantize(u64 word, int power, bool &changed) {
  const int exp = int((word >> 52) & 2047);
  const u64 m = (word & ((u64{1} << 52) - 1)) | (u64(exp != 0) << 52);
  changed = false;
  if (!m)
    return 0;
  const int shift = power + (exp ? exp : 1) - 1075;
  if (shift >= 0)
    return u128(m) << shift;
  if (shift < -53) {
    changed = true;
    return 0;
  }
  const u64 q = m >> -shift;
  const u64 tail = m - (q << -shift);
  const u64 half_unit = u64{1} << (-shift - 1);
  changed = tail != 0;
  return q + (tail > half_unit || (tail == half_unit && (q & 1)));
}

inline int centered(int value, int modulus) {
  const int t = value % modulus;
  return t < -modulus / 2 ? t + modulus : (2 * t >= modulus ? t - modulus : t);
}
} // namespace detail

// A packed row owns its data. Each channel is contiguous and can be
// passed to a byte matrix kernel or partitioned among workers.
class Row {
public:
  static constexpr std::size_t max_size = 131071;

  explicit Row(const double *x, std::size_t n, std::ptrdiff_t stride = 1) {
    if (n > max_size || (n && !x) || stride <= 0 ||
        (n > 1 && stride > std::numeric_limits<std::ptrdiff_t>::max() /
                               std::ptrdiff_t(n - 1)))
      throw std::invalid_argument("invalid dot row shape");
    values_.resize(n);
    detail::Accumulator square;
    for (std::size_t i = 0; i < n; ++i) {
      const double v = x[std::ptrdiff_t(i) * stride];
      if (((detail::encoding(v) >> 52) & 2047) == 2047)
        throw std::invalid_argument("dot row must be finite");
      values_[i] = v;
      square.addSquare(v);
    }
    scale_ = detail::scale(square);
    grid_ = values_;
    data_.resize(24 * n);
    for (std::size_t i = 0; i < n; ++i) {
      const auto word = detail::encoding(values_[i]);
      const bool minus = word >> 63;
      bool changed;
      const u128 a = detail::quantize(word, scale_, changed);
      if (changed) {
        altered_.push_back(i);
        // A rounded coordinate has at most 53 significant bits.
        grid_[i] = q112::rounded({{u64(a), 0, 0}, minus}, -scale_);
      }
      for (int r = 0; r < 24; ++r) {
        const int m = q112::moduli[r];
        const int v = int(a % m);
        data_[r * n + i] = std::int8_t(detail::centered(minus ? -v : v, m));
      }
    }
    while (error_root_ * error_root_ < altered_.size())
      ++error_root_;
  }

  std::size_t size() const { return values_.size(); }
  int scale() const { return scale_; }
  const std::int8_t *channel(int r) const {
    if (r < 0 || r >= 24)
      throw std::out_of_range("dot channel");
    return size() ? data_.data() + r * size() : nullptr;
  }
  const std::vector<double> &original() const { return values_; }
  const std::vector<double> &grid() const { return grid_; }
  const std::vector<std::size_t> &changed() const { return altered_; }
  std::size_t error_root() const { return error_root_; }

private:
  int scale_ = 0;
  std::size_t error_root_ = 0;
  std::vector<double> values_, grid_;
  std::vector<std::size_t> altered_;
  std::vector<std::int8_t> data_;
};

enum class Decision { enclosure, coordinate_bound, correction, exact };

struct Dot {
  u64 bits;
  Result grid;
  Decision decision;
  std::size_t examined;

  double value() const {
    double x;
    std::memcpy(&x, &bits, sizeof x);
    return x;
  }
};

// Expand the integer product about the two scaled original rows.
// The last term has at most min(m,n) nonzero residual products.
inline u128 input_radius(const Row &x, const Row &y) {
  const auto both = std::min(x.changed().size(), y.changed().size());
  return (u128(x.error_root() + y.error_root()) << 88) + (both + 3) / 4;
}

namespace detail {
template <class Visit>
inline std::size_t visit_changes(const Row &x, const Row &y, Visit visit) {
  const auto &a = x.changed(), &b = y.changed();
  std::size_t i = 0, j = 0, count = 0;
  while (i < a.size() || j < b.size()) {
    const auto u = i < a.size() ? a[i] : x.size();
    const auto v = j < b.size() ? b[j] : y.size();
    visit(std::min(u, v), u <= v, v <= u);
    i += u <= v;
    j += v <= u;
    ++count;
  }
  return count;
}

inline u128 grid_integer(const Row &x, std::size_t i) {
  bool changed;
  return quantize(encoding(x.grid()[i]), x.scale(), changed);
}
inline u128 coordinate_radius(const Row &x, const Row &y,
                              std::size_t &examined) {
  // Expand about the grid inputs, retaining only changed positions.
  u128 quarters = 0;
  examined = detail::visit_changes(x, y, [&](std::size_t i, bool a, bool b) {
    if (a)
      quarters += 2 * detail::grid_integer(y, i);
    if (b)
      quarters += 2 * detail::grid_integer(x, i);
    quarters += a && b;
  });
  return (quarters + 3) / 4;
}

inline std::vector<Change> changed_pairs(const Row &x, const Row &y,
                                         std::size_t examined) {
  std::vector<Change> changes;
  changes.reserve(examined);
  detail::visit_changes(x, y, [&](std::size_t i, bool, bool) {
    changes.push_back(
        {x.original()[i], y.original()[i], x.grid()[i], y.grid()[i]});
  });
  return changes;
}

template <bool subtract>
inline Dot finish_pair(const range24::TableView &plan, const Row &x,
                       const Row &y, const int *sums, double entry) {
  if constexpr (subtract)
    if (((encoding(entry) >> 52) & 2047) == 2047)
      throw std::invalid_argument("nonfinite matrix entry");
  if (!plan.entries || !sums || x.size() != y.size())
    throw std::invalid_argument("invalid dot plan, sums or dimensions");
  int c[24];
  for (int r = 0; r < 24; ++r)
    c[r] = detail::centered(sums[r], q112::moduli[r]);
  const int shift = -x.scale() - y.scale();
  q112::Integer z{};
  Certificate cert{};
  if constexpr (subtract) {
    auto &v = cert.value;
    cert.certain =
        certify_reduced_update(plan, c, shift, input_radius(x, y),
                               encoding(entry), v.bits, z, &v.lookups);
    if (!cert.certain)
      v.bits = rounded_update_bits(encoding(entry), z, shift);
  } else
    cert = certify_reduced_bits(plan, c, shift, input_radius(x, y), &z);
  Dot out{cert.value.bits, cert.value, Decision::enclosure, 0};
  if (cert.certain)
    return out;

  const auto tighter = coordinate_radius(x, y, out.examined);
  bool known;
  if constexpr (subtract) {
    u64 word;
    known = certify_update(encoding(entry), z, shift, tighter, word);
  } else
    known = accepts_radius(z, shift, tighter);
  if (known) {
    out.decision = Decision::coordinate_bound;
    return out;
  }

  // Replacing one grid product costs two exact deposits. Rebuild
  // directly when the replacements plus the six limbs cost as much.
  if (2 * out.examined + 6 < x.size()) {
    auto changes = changed_pairs(x, y, out.examined);
    if (replace_grid<subtract>(z, shift, changes.data(), changes.size(), entry,
                               out.bits)) {
      out.decision = Decision::correction;
      return out;
    }
  }
  detail::Accumulator sum;
  if constexpr (subtract)
    sum.add(entry);
  for (std::size_t i = 0; i < x.size(); ++i)
    sum.addProduct(subtract ? -x.original()[i] : x.original()[i],
                   y.original()[i]);
  out.bits = detail::encoding(sum.value());
  out.decision = Decision::exact;
  return out;
}

template <bool subtract>
inline Dot host_pair(const range24::TableView &plan, const Row &x, const Row &y,
                     double entry) {
  static_assert(std::numeric_limits<int>::digits >= 31);
  if (x.size() != y.size())
    throw std::invalid_argument("different dot lengths");
  int sums[24]{};
  for (int r = 0; r < 24; ++r) {
    const auto *a = x.channel(r), *b = y.channel(r);
    for (std::size_t i = 0; i < x.size(); ++i)
      sums[r] += int(a[i]) * int(b[i]);
  }
  return finish_pair<subtract>(plan, x, y, sums, entry);
}
} // namespace detail

// Each of the 24 sums must be congruent to the exact integer dot
// of the corresponding channels. A raw signed 32-bit sum suffices.
inline Dot finish(const range24::TableView &plan, const Row &x, const Row &y,
                  const int *sums) {
  return detail::finish_pair<false>(plan, x, y, sums, 0);
}

// The same sums suffice to round entry - dot(x,y) once. The grid
// field now describes the update with both rows rounded to the grid.
inline Dot finish_update(const range24::TableView &plan, const Row &x,
                         const Row &y, const int *sums, double entry) {
  return detail::finish_pair<true>(plan, x, y, sums, entry);
}

// Reference host multiplication. Supply outside channel products to
// finish or finish_update to replace the loop over the input rows.
inline Dot dot(const range24::TableView &plan, const Row &x, const Row &y) {
  return detail::host_pair<false>(plan, x, y, 0);
}
inline Dot update(const range24::TableView &plan, const Row &x, const Row &y,
                  double entry) {
  return detail::host_pair<true>(plan, x, y, entry);
}
} // namespace rgsm::round24

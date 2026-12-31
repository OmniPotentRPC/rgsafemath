// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Geometry kernels over separate x, y and z arrays, for C++17 and later. The
// header needs no library. Each kernel exists for two, four and eight lanes on
// x86-64, and for one lane elsewhere or with RGSAFEMATH_LANES_SCALAR defined,
// with the same bits at every width. The kernels in rgsafemath::lanes pick the
// widest set that the processor has. A program compiles its own loop over Pack
// for each set with rgsafemath_lanes_each.hpp.
#ifndef RGSAFEMATH_LANES_HPP
#define RGSAFEMATH_LANES_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(RGSAFEMATH_LANES_SCALAR)
#define RGSAFEMATH_LANES_X86 1
#include <immintrin.h>
#endif

#if defined(__GNUC__)
#define RGSAFEMATH_LANES_INLINE __attribute__((always_inline)) static inline
#define RGSAFEMATH_LANES_MEMBER __attribute__((always_inline)) inline
#else
#define RGSAFEMATH_LANES_INLINE static inline
#define RGSAFEMATH_LANES_MEMBER inline
#endif

namespace rgsafemath {
namespace lanes {

/// Arrays that a kernel writes a whole pack at a time need this many spare elements.
constexpr int widest = 8;

/// A cell whose edge vectors are (lx, 0, 0), (xy, ly, 0) and (xz, yz, lz), at an origin.
/// With `tilted` false the last six values are not read.
struct Cell {
    double lx, ly, lz;
    bool tilted;
    double xy, xz, yz;
    double ox, oy, oz;
};

/// The corners of a box and the largest squared distance of a point from the origin.
struct Extent {
    double low[3];
    double high[3];
    double far2;
};

/// Where `within` writes the sites it keeps: position in the search, difference and square.
struct Kept {
    int *index;
    double *x, *y, *z, *square;
    int room;
};

} // namespace lanes
} // namespace rgsafemath

#define RGSAFEMATH_LANES_EACH "rgsafemath_lanes_body.hpp"
#include "rgsafemath_lanes_each.hpp"

namespace rgsafemath {
namespace lanes {

#if defined(RGSAFEMATH_LANES_X86)
/// Lanes of the widest set on this processor: two, four or eight.
static inline int width() noexcept {
    static const int found = []() noexcept {
        __builtin_cpu_init();
        const bool four = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                          __builtin_cpu_supports("popcnt");
        if (four && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq"))
            return 8;
        return four ? 4 : 2;
    }();
    return found;
}
#else
static inline int width() noexcept { return 1; }
#endif

/// Return the call of a function that `rgsafemath_lanes_each.hpp` compiled once per set inside
/// the namespace `scope`, from the widest set on this processor.
#if defined(RGSAFEMATH_LANES_X86)
#define RGSAFEMATH_LANES_PICK(scope, ...)              \
    switch (::rgsafemath::lanes::width()) {            \
    case 8: return scope::avx512::__VA_ARGS__;         \
    case 4: return scope::avx2::__VA_ARGS__;           \
    default: return scope::sse2::__VA_ARGS__;          \
    }
#else
#define RGSAFEMATH_LANES_PICK(scope, ...) return scope::scalar::__VA_ARGS__;
#endif

/// Squared distances from a point to `n` sites.
static inline void squares(double px, double py, double pz, const double *x, const double *y,
                           const double *z, std::size_t n, double *square) noexcept {
    RGSAFEMATH_LANES_PICK(::rgsafemath::lanes, squares(px, py, pz, x, y, z, n, square))
}

/// The point minus each of `n` sites, wrapped into the cell, with its squared length. A straight
/// cell wraps each axis into [-l/2, l/2). A tilted cell rounds the fractional difference, halves
/// away from zero. Its wrap is the shortest one when it is below half the smallest width.
static inline void wrap(const Cell &cell, double px, double py, double pz, const double *x,
                        const double *y, const double *z, std::size_t n, double *dx, double *dy,
                        double *dz, double *square) noexcept {
    RGSAFEMATH_LANES_PICK(::rgsafemath::lanes, wrap(cell, px, py, pz, x, y, z, n, dx, dy, dz, square))
}

/// The bin of `n` coordinates in a period that starts at `low` and has `bins` bins of `width` each.
/// Every bin is from 0 to `bins - 1`, and `bins` is from 1 to 2^31 - 1. A coordinate more than 2^52
/// periods away is less precise than a period, so its bin says nothing about its place. A coordinate
/// that is infinite or not a number gets 0. `bin` has room for `n` rounded up to a multiple of eight.
static inline void periodic_bins(const double *x, int n, double low, double period, double width,
                                 int bins, int *bin) noexcept {
    RGSAFEMATH_LANES_PICK(::rgsafemath::lanes, periodic_bins(x, n, low, period, width, bins, bin))
}

/// The bin of `n` numbers on a line whose bins start at `low` and are `width` wide each. A number
/// below them gets -1 and one above them gets `bins`, which stays below 2^31. A coordinate that is
/// not a number gets -1. `bin` has room for `n` rounded up to a multiple of eight.
static inline void line_bins(const double *x, int n, double low, double width, int bins,
                             int *bin) noexcept {
    RGSAFEMATH_LANES_PICK(::rgsafemath::lanes, line_bins(x, n, low, width, bins, bin))
}

/// The box around `n >= 1` points. The arrays hold `n` rounded up to a multiple of eight, and
/// the last elements repeat points of the set.
static inline Extent extent(const double *x, const double *y, const double *z, int n) noexcept {
    RGSAFEMATH_LANES_PICK(::rgsafemath::lanes, extent(x, y, z, n))
}

/// The largest squared distance of `n` points from the origin. A point with a coordinate that is
/// not a number is left out.
static inline double farthest(const double *x, const double *y, const double *z, int n) noexcept {
    RGSAFEMATH_LANES_PICK(::rgsafemath::lanes, farthest(x, y, z, n))
}

/// The positions of `n` keys in ascending order of the key, equal keys in their own order. Each key
/// is compared with every other and nothing branches on the result, which is faster than a sort up
/// to about a hundred keys. A key is a number.
static inline void ascending(const double *key, int n, int *at) noexcept {
    RGSAFEMATH_LANES_PICK(::rgsafemath::lanes, ascending(key, n, at))
}

/// Differences from a point to `n` sites whose square is above `inner2` and at most `outer2`.
/// Returns how many are kept, from first to last, and stops when `kept` has no more room.
static inline int within(double px, double py, double pz, const double *x, const double *y,
                         const double *z, int n, double inner2, double outer2,
                         const Kept &kept) noexcept {
    RGSAFEMATH_LANES_PICK(::rgsafemath::lanes, within(px, py, pz, x, y, z, n, inner2, outer2, kept))
}

} // namespace lanes
} // namespace rgsafemath

#endif // RGSAFEMATH_LANES_HPP

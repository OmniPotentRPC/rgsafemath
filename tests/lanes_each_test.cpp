// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// A program that compiles its own loops for every set of lanes. The twofold
// sums are compared with integers, and every set returns the same bits.

#include <rgsafemath_lanes.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>

#define RGSAFEMATH_LANES_EACH "lanes_each_body.hpp"
#include <rgsafemath_lanes_each.hpp>

namespace {

__extension__ typedef __int128 Wide;

void dot(const double *a, const double *b, const int *at, int n, double *out) {
    RGSAFEMATH_LANES_PICK(each, dot(a, b, at, n, out))
}
void squares(const double *x, const double *y, double *hi, double *lo) {
    RGSAFEMATH_LANES_PICK(each, squares(x, y, hi, lo))
}
double plain(const double *a, const double *b) { RGSAFEMATH_LANES_PICK(each, plain(a, b)) }

int failures = 0;
void check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", what);
        ++failures;
    }
}

std::uint64_t state = 20261229;
double whole(int bits) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double size = static_cast<double>(state >> (64 - bits));
    return state & 1u ? -size : size;
}

double size(Wide v) { return static_cast<double>(v < 0 ? -v : v); }

} // namespace

int main() {
    constexpr int n = 64;
    double a[n], b[n], x[8], y[8];
    int at[n];
    for (int round = 0; round < 2000; ++round) {
        Wide sum = 0, most = 0;
        for (int k = 0; k < n; ++k) {
            a[k] = whole(53);
            b[k] = whole(53);
            at[k] = (k * 29 + round) % n;
        }
        // The last products cancel most of the sum.
        for (int k = 0; k < n / 2; ++k) {
            a[n / 2 + k] = -a[k];
            at[n / 2 + k] = at[k];
        }
        a[0] += 1.0;
        for (int k = 0; k < n; ++k) {
            const Wide term = static_cast<Wide>(a[k]) * static_cast<Wide>(b[at[k]]);
            sum += term;
            most += term < 0 ? -term : term;
        }
        double out[2];
        dot(a, b, at, n, out);
        const Wide found = static_cast<Wide>(out[0]) + static_cast<Wide>(out[1]);
        check(size(found - sum) <= 0x1p-99 * size(most), "twofold dot product");
        for (int k = 0; k < 8; ++k) {
            x[k] = whole(50);
            y[k] = whole(20);
        }
        double hi[8], lo[8];
        squares(x, y, hi, lo);
        for (int k = 0; k < 8; ++k) {
            const Wide p = static_cast<Wide>(x[k]), q = static_cast<Wide>(y[k]);
            const Wide want = 3 * (p * p - q * q) + q;
            const Wide got = static_cast<Wide>(hi[k]) + static_cast<Wide>(lo[k]);
            check(size(got - want) <= 0x1p-100 * size(want), "twofold product");
            check(hi[k] == hi[k] + lo[k], "the low part is below the last bit");
        }
#if defined(RGSAFEMATH_LANES_X86)
        double two[2], again[8], low[8];
        each::sse2::dot(a, b, at, n, two);
        check(std::memcmp(two, out, sizeof(two)) == 0, "dot product with two lanes");
        each::sse2::squares(x, y, again, low);
        check(std::memcmp(hi, again, sizeof(hi)) == 0 && std::memcmp(lo, low, sizeof(lo)) == 0,
              "twofold product with two lanes");
        if (rgsafemath::lanes::width() > 4) {
            each::avx2::dot(a, b, at, n, two);
            check(std::memcmp(two, out, sizeof(two)) == 0, "dot product with four lanes");
            each::avx2::squares(x, y, again, low);
            check(std::memcmp(hi, again, sizeof(hi)) == 0 && std::memcmp(lo, low, sizeof(lo)) == 0,
                  "twofold product with four lanes");
        }
#endif
    }
    const double one[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    check(plain(one, one) == 204.0 - 8.0, "plain sum of eight");
    return failures == 0 ? 0 : 1;
}

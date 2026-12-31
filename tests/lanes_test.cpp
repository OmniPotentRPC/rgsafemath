// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// The kernels of rgsafemath_lanes.hpp against their definitions, one element
// at a time. Every width returns the bits of the scalar expression.

#include <rgsafemath_lanes.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

namespace lanes = rgsafemath::lanes;

namespace {

struct Kernels {
    decltype(&lanes::squares) squares;
    decltype(&lanes::wrap) wrap;
    decltype(&lanes::extent) extent;
    decltype(&lanes::within) within;
    decltype(&lanes::farthest) farthest;
    decltype(&lanes::periodic_bins) periodic_bins;
    decltype(&lanes::ascending) ascending;
    decltype(&lanes::line_bins) line_bins;
};
#define KERNELS(set)                                                                               \
    Kernels {                                                                                      \
        set::squares, set::wrap, set::extent, set::within, set::farthest, set::periodic_bins,      \
            set::ascending, set::line_bins                                                         \
    }

// Keeps each operation of the reference apart from the next.
double apart(double x) {
    volatile double v = x;
    return v;
}
double length2(double x, double y, double z) {
    return apart(apart(apart(x * x) + apart(y * y)) + apart(z * z));
}
bool same(double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

struct Draw {
    std::uint64_t state = 20261229;
    double operator()(double scale) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return scale * (static_cast<double>(state >> 11) * 0x1p-52 - 1.0);
    }
};

struct Sites {
    std::vector<double> x, y, z;
    explicit Sites(std::size_t n, double scale, Draw &draw) {
        const std::size_t room = (n + 7) / 8 * 8;
        for (std::size_t i = 0; i < n; ++i) {
            x.push_back(draw(scale));
            y.push_back(draw(scale));
            z.push_back(draw(scale));
        }
        while (x.size() < room) {
            x.push_back(x[0]);
            y.push_back(y[0]);
            z.push_back(z[0]);
        }
    }
};

bool squares(const Kernels &use, Draw &draw) {
    for (std::size_t n = 0; n < 40; ++n) {
        Sites s(n + 1, 9.0, draw);
        std::vector<double> out(n + 1, -1.0);
        use.squares(0.3, -1.7, 2.9, s.x.data(), s.y.data(), s.z.data(), n, out.data());
        for (std::size_t i = 0; i < n; ++i)
            CHECK(same(out[i], length2(0.3 - s.x[i], -1.7 - s.y[i], 2.9 - s.z[i])));
        CHECK(out[n] == -1.0);
    }
    return true;
}

void wrap_one(const lanes::Cell &c, const double *p, const double *q, double *d) {
    if (!c.tilted) {
        const double l[3] = {c.lx, c.ly, c.lz};
        for (int k = 0; k < 3; ++k) {
            const double raw = apart(p[k] - q[k]);
            d[k] = apart(raw - apart(l[k] * std::floor(apart(apart(raw / l[k]) + 0.5))));
        }
        return;
    }
    double f[2][3];
    const double *at[2] = {p, q};
    for (int i = 0; i < 2; ++i) {
        f[i][2] = apart(apart(at[i][2] - c.oz) / c.lz);
        f[i][1] = apart(apart(apart(at[i][1] - c.oy) - apart(c.yz * f[i][2])) / c.ly);
        f[i][0] = apart(
            apart(apart(apart(at[i][0] - c.ox) - apart(c.xy * f[i][1])) - apart(c.xz * f[i][2])) /
            c.lx);
    }
    double g[3];
    for (int k = 0; k < 3; ++k) {
        const double raw = apart(f[0][k] - f[1][k]);
        g[k] = apart(raw - std::round(raw));
    }
    d[0] = apart(apart(apart(c.lx * g[0]) + apart(c.xy * g[1])) + apart(c.xz * g[2]));
    d[1] = apart(apart(c.ly * g[1]) + apart(c.yz * g[2]));
    d[2] = apart(c.lz * g[2]);
}

bool wrap(const Kernels &use, Draw &draw) {
    const lanes::Cell cells[] = {{11.0, 13.0, 17.0, false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
                                 {11.0, 13.0, 17.0, true, 3.1, -2.2, 4.4, 0.5, -0.25, 7.0}};
    for (const auto &cell : cells) {
        for (std::size_t n = 0; n < 40; ++n) {
            Sites s(n + 1, 40.0, draw);
            // A difference of exactly half an edge.
            s.x[0] = 0.25 - 0.5 * cell.lx;
            std::vector<double> d[4];
            for (auto &v : d) v.assign(n + 1, -99.0);
            const double p[3] = {0.25, -3.5, 5.75};
            use.wrap(cell, p[0], p[1], p[2], s.x.data(), s.y.data(), s.z.data(), n, d[0].data(),
                     d[1].data(), d[2].data(), d[3].data());
            for (std::size_t i = 0; i < n; ++i) {
                const double q[3] = {s.x[i], s.y[i], s.z[i]};
                double want[3];
                wrap_one(cell, p, q, want);
                for (int k = 0; k < 3; ++k) CHECK(same(d[k][i], want[k]));
                CHECK(same(d[3][i], length2(want[0], want[1], want[2])));
            }
            for (const auto &v : d) CHECK(v[n] == -99.0);
        }
    }
    return true;
}

bool boxes(const Kernels &use, Draw &draw) {
    for (int n = 1; n < 40; ++n) {
        const Sites s(static_cast<std::size_t>(n), 1.0, draw);
        const lanes::Extent box = use.extent(s.x.data(), s.y.data(), s.z.data(), n);
        lanes::Extent plain = {{s.x[0], s.y[0], s.z[0]}, {s.x[0], s.y[0], s.z[0]}, 0.0};
        for (int i = 0; i < n; ++i) {
            const double p[3] = {s.x[i], s.y[i], s.z[i]};
            for (int k = 0; k < 3; ++k) {
                plain.low[k] = std::min(plain.low[k], p[k]);
                plain.high[k] = std::max(plain.high[k], p[k]);
            }
            plain.far2 = std::max(plain.far2, length2(p[0], p[1], p[2]));
        }
        for (int k = 0; k < 3; ++k)
            CHECK(box.low[k] == plain.low[k] && box.high[k] == plain.high[k]);
        CHECK(box.far2 == plain.far2);
        CHECK(use.farthest(s.x.data(), s.y.data(), s.z.data(), n) == plain.far2);
        {
            // Bins against long double, away from the edges, and on both ends of the period.
            const double low = -3.25, period = 7.5;
            const int bins = 11;
            const double width = period / bins;
            std::vector<double> at(s.x.begin(), s.x.begin() + n);
            at[0] = low;
            if (n > 2)
                at[1] = low + period, at[2] = std::nextafter(low, -10.0);
            std::vector<int> bin(n + 8, -7);
            use.periodic_bins(at.data(), n, low, period, width, bins, bin.data());
            for (int i = 0; i < n; ++i) {
                CHECK(bin[i] >= 0 && bin[i] < bins);
                long double turn = (static_cast<long double>(at[i]) - low) / period;
                turn = (turn - std::floor(turn)) * bins;
                const long double part = turn - std::floor(turn);
                if (part > 1e-12L && part < 1.0L - 1e-12L)
                    CHECK(bin[i] == static_cast<int>(turn));
            }
            CHECK(bin[0] == 0 && bin[(n + 7) / 8 * 8] == -7);
            if (n > 2)
                CHECK(bin[1] == 0 && (bin[2] == 0 || bin[2] == bins - 1));
            // A period far below the spacing of the coordinates.
            const double inf = std::numeric_limits<double>::infinity();
            const double far[] = {1e18, -1e18, 1e20, -1.2285323663837153e30, 1e300, -1e300,
                                  inf,  -inf,  std::numeric_limits<double>::quiet_NaN()};
            for (const double wide : {0.3, 3.141592653589793, 7.3}) {
                int out[16];
                use.periodic_bins(far, 9, 0.0, wide, wide / 10, 10, out);
                for (int i = 0; i < 9; ++i) CHECK(out[i] >= 0 && out[i] < 10);
                CHECK(out[6] == 0 && out[7] == 0 && out[8] == 0);
            }
        }
        std::vector<double> holes = s.y;
        double rest = 0.0;
        for (int i = 0; i < n; ++i) {
            if (i % 3 == 1)
                holes[i] = std::numeric_limits<double>::quiet_NaN();
            else
                rest = std::max(rest, length2(s.x[i], s.y[i], s.z[i]));
        }
        CHECK(use.farthest(s.x.data(), holes.data(), s.z.data(), n) == rest);
    }
    return true;
}

bool within(const Kernels &use, Draw &draw) {
    for (int n = 0; n < 60; ++n) {
        const Sites s(static_cast<std::size_t>(n) + 1, 2.0, draw);
        for (const int room : {n + 1, 3}) {
            std::vector<int> index(static_cast<std::size_t>(room), -1);
            std::vector<double> d[4];
            for (auto &v : d) v.assign(static_cast<std::size_t>(room), 0.0);
            const int found =
                use.within(0.1, 0.2, -0.3, s.x.data(), s.y.data(), s.z.data(), n, 0.5, 3.0,
                           {index.data(), d[0].data(), d[1].data(), d[2].data(), d[3].data(), room});
            int at = 0;
            for (int i = 0; i < n && at < room; ++i) {
                const double v[3] = {apart(0.1 - s.x[i]), apart(0.2 - s.y[i]),
                                     apart(-0.3 - s.z[i])};
                const double square = length2(v[0], v[1], v[2]);
                if (!(square > 0.5 && square <= 3.0))
                    continue;
                CHECK(at < found && index[at] == i && same(d[3][at], square));
                for (int k = 0; k < 3; ++k) CHECK(same(d[k][at], v[k]));
                ++at;
            }
            CHECK(at == found);
        }
    }
    return true;
}

bool ascending(const Kernels &use, Draw &draw) {
    for (int n = 0; n < 80; ++n) {
        for (const double step : {0.0, 0.25}) {
            // A step makes equal keys. The guard elements stay as they are.
            const auto room = static_cast<std::size_t>(n + 2);
            std::vector<double> key(room, -9.0);
            for (int i = 0; i < n; ++i) {
                const double v = draw(2.0);
                key[static_cast<std::size_t>(i)] = step > 0.0 ? step * std::floor(v / step) : v;
            }
            std::vector<int> at(room, -7), want(static_cast<std::size_t>(n));
            use.ascending(key.data(), n, at.data());
            for (int i = 0; i < n; ++i) want[static_cast<std::size_t>(i)] = i;
            std::stable_sort(want.begin(), want.end(), [&](int a, int b) {
                return key[static_cast<std::size_t>(a)] < key[static_cast<std::size_t>(b)];
            });
            for (int i = 0; i < n; ++i)
                CHECK(at[static_cast<std::size_t>(i)] == want[static_cast<std::size_t>(i)]);
            CHECK(at[room - 1] == -7 && at[room - 2] == -7);
        }
    }
    return true;
}

bool bins(const Kernels &use, Draw &draw) {
    const double low = -3.25, width = 0.7;
    const int number = 9;
    const double nan = std::numeric_limits<double>::quiet_NaN(),
                 inf = std::numeric_limits<double>::infinity();
    for (int n = 0; n < 40; ++n) {
        std::vector<double> x;
        for (int i = 0; i < n; ++i) x.push_back(draw(6.0));
        const double odd[] = {low,   std::nextafter(low, -10.0), nan, inf, -inf,
                              1e300, low + 9.5 * width};
        for (int i = 0; i < n && i < 7; ++i) x[static_cast<std::size_t>(n - 1 - i)] = odd[i];
        std::vector<int> bin(static_cast<std::size_t>(n) + 9, -7);
        use.line_bins(x.data(), n, low, width, number, bin.data());
        for (int i = 0; i < n; ++i) {
            const double v = x[static_cast<std::size_t>(i)];
            const double at = std::floor(apart(apart(v - low) / width));
            const int want = !(at >= 0.0) ? -1 : at >= number ? number : static_cast<int>(at);
            CHECK(bin[static_cast<std::size_t>(i)] == want);
        }
        CHECK(bin[static_cast<std::size_t>((n + 7) / 8 * 8)] == -7);
    }
    return true;
}

// The operations of one set of lanes.
#define CHECK_PACK(set, attribute)                                                                 \
    attribute bool pack_##set() {                                                                  \
        namespace here = lanes::set;                                                               \
        using here::Pack;                                                                          \
        const double inf = std::numeric_limits<double>::infinity();                                \
        const double xs[] = {0.0,          -0.0,  0.5,          -0.5,                              \
                             1.5,          2.5,   -2.5,         0.49999999999999994,               \
                             0.3,          -0.7,  0x1p51 + 0.5, -0x1p52 - 1.0,                     \
                             0x1p52 - 0.5, 1e300, inf,          -inf,                              \
                             5e-324,       -1.0};                                                  \
        for (const double x : xs) {                                                                \
            double out[8];                                                                         \
            here::floor(Pack(x)).store(out);                                                       \
            CHECK(same(out[0], std::floor(x)));                                                    \
            here::ceil(Pack(x)).store(out);                                                        \
            CHECK(same(out[0], std::ceil(x)));                                                     \
            here::rint(Pack(x)).store(out);                                                        \
            CHECK(same(out[0], std::rint(x)));                                                     \
            here::round(Pack(x)).store(out);                                                       \
            CHECK(same(out[0], std::round(x)));                                                    \
            here::with_sign(Pack(x), Pack(-3.0)).store(out);                                       \
            CHECK(same(out[0], std::copysign(x, -3.0)));                                           \
            (-Pack(x)).store(out);                                                                 \
            CHECK(same(out[0], -x));                                                               \
        }                                                                                          \
        double in[8] = {1, 2, 3, 4, 5, 6, 7, 8};                                                   \
        const Pack a = Pack::load(in);                                                             \
        CHECK(here::reduce_min(a) == 1.0 && here::reduce_max(a) == Pack::width);                   \
        for (int n = 0; n <= 9; ++n) {                                                             \
            double out[8];                                                                         \
            here::load_first(in, n, -4.0).store(out);                                              \
            for (int k = 0; k < Pack::width; ++k) CHECK(out[k] == (k < n ? in[k] : -4.0));         \
            for (double &v : out) v = -4.0;                                                        \
            here::store_first(a, out, n);                                                          \
            for (int k = 0; k < 8; ++k)                                                            \
                CHECK(out[k] == (k < n && k < Pack::width ? in[k] : -4.0));                        \
        }                                                                                          \
        for (unsigned set = 0; set < (1u << Pack::width); ++set) {                                 \
            double flag[8], out[8];                                                                \
            for (int k = 0; k < 8; ++k) flag[k] = (set >> k) & 1u ? 1.0 : 0.0;                     \
            const here::Mask m = Pack::load(flag) > Pack(0.5);                                     \
            CHECK(here::bits(m) == set);                                                           \
            here::compress(m, a, out);                                                             \
            int at = 0;                                                                            \
            for (int k = 0; k < Pack::width; ++k) {                                                \
                if ((set >> k) & 1u)                                                               \
                    CHECK(out[at++] == in[k]);                                                     \
            }                                                                                      \
        }                                                                                          \
        for (int n = 1; n <= 19; ++n) {                                                            \
            Pack column[19];                                                                       \
            for (int c = 0; c < n; ++c) column[c] = a + Pack(10.0 * c);                            \
            for (int rows = 1; rows <= Pack::width; ++rows) {                                      \
                std::vector<double> to(static_cast<std::size_t>(8 * 20), -4.0);                    \
                here::store_rows(column, n, rows, to.data(), 20);                                  \
                for (int r = 0; r < 8; ++r) {                                                      \
                    for (int c = 0; c < 20; ++c)                                                   \
                        CHECK(to[static_cast<std::size_t>(r * 20 + c)] ==                          \
                              (r < rows && c < n ? in[r] + 10.0 * c : -4.0));                      \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        const double steps[8] = {1.0, 0x1p-53, 0x1p-53, 0x1p-53, -1.0, 0x1p-60, 3.0, -3.0};        \
        CHECK(here::Eight::load(steps).pairwise_sum() ==                                           \
              apart(apart(apart(steps[0] + steps[1]) + apart(steps[2] + steps[3])) +               \
                    apart(apart(steps[4] + steps[5]) + apart(steps[6] + steps[7]))));              \
        const double fa[8] = {1.0 + 0x1p-27, -1.0 - 0x1p-27, 3.0, 0x1p30, 1.5, 0.0, -0.0, 7.0};    \
        const double fb[8] = {1.0 + 0x1p-27, 1.0 + 0x1p-27, 1.0 / 3.0, 0x1p30, -2.5, 1.0, 1.0, 0.1};\
        const double fc[8] = {-1.0 - 0x1p-26, 1.0 + 0x1p-26, -1.0, -0x1p60, 3.75, -0.0, 0.0, -0.7};\
        for (int k = 0; k < 8; k += Pack::width) {                                                 \
            double sum[8], rest[8];                                                                \
            const Pack x = Pack::load(fa + k), y = Pack::load(fb + k), z = Pack::load(fc + k);     \
            here::mul_add(x, y, z).store(sum);                                                     \
            here::mul_sub(x, y, z).store(rest);                                                    \
            for (int j = 0; j < Pack::width; ++j)                                                  \
                CHECK(same(sum[j], std::fma(fa[k + j], fb[k + j], fc[k + j])) &&                   \
                      same(rest[j], std::fma(fa[k + j], fb[k + j], -fc[k + j])));                  \
        }                                                                                          \
        for (int from = 0; from < 256; from += Pack::width) {                                      \
            std::uint8_t byte[8];                                                                  \
            for (int k = 0; k < 8; ++k) byte[k] = static_cast<std::uint8_t>(from + k);             \
            for (const int limit : {-1000, -1, 0, 1, 3, 127, 128, 129, 200, 255, 256, 1000}) {     \
                const unsigned below = here::bytes_below(byte, limit);                             \
                CHECK(below < (1u << Pack::width));                                                \
                for (int k = 0; k < Pack::width; ++k)                                              \
                    CHECK(((below >> k) & 1u) == (byte[k] < limit ? 1u : 0u));                     \
            }                                                                                      \
        }                                                                                          \
        for (unsigned set = 0; set < (1u << Pack::width); ++set) {                                 \
            int at[9], found = 0;                                                                  \
            for (int &v : at) v = -7;                                                              \
            const int number = here::store_positions(set, 40, at);                                 \
            for (int k = 0; k < Pack::width; ++k) {                                                \
                if ((set >> k) & 1u)                                                               \
                    CHECK(at[found++] == 40 + k);                                                  \
            }                                                                                      \
            CHECK(number == found && at[Pack::width] == -7);                                       \
        }                                                                                          \
        const Pack nan(std::numeric_limits<double>::quiet_NaN());                                  \
        CHECK(here::bits(nan < a) == 0 && here::bits(nan >= a) == 0 &&                             \
              here::bits(nan == nan) == 0);                                                        \
        return true;                                                                               \
    }

#if defined(RGSAFEMATH_LANES_X86)
CHECK_PACK(sse2, )
CHECK_PACK(avx2, __attribute__((target("avx2,fma,popcnt"))))
CHECK_PACK(avx512, __attribute__((target("avx512f,avx512dq,avx2,fma,popcnt"))))
#else
CHECK_PACK(scalar, )
#endif

} // namespace

int main() {
#if defined(__FMA__) && defined(__x86_64__)
    // One build of this file has the instruction in all of its code.
    if (!__builtin_cpu_supports("fma")) return 77;
#endif
    Draw draw;
    std::vector<Kernels> sets = {KERNELS(lanes)};
#if defined(RGSAFEMATH_LANES_X86)
    sets.push_back(KERNELS(lanes::sse2));
    if (lanes::width() >= 4) sets.push_back(KERNELS(lanes::avx2));
    if (lanes::width() >= 8) sets.push_back(KERNELS(lanes::avx512));
#endif
    for (const Kernels &use : sets) {
        if (!squares(use, draw) || !wrap(use, draw) || !boxes(use, draw) || !within(use, draw) ||
            !ascending(use, draw) || !bins(use, draw))
            return 1;
    }
#if defined(RGSAFEMATH_LANES_X86)
    if (!pack_sse2()) return 2;
    if (lanes::width() >= 4 && !pack_avx2()) return 3;
    if (lanes::width() >= 8 && !pack_avx512())
        return 4;
#else
    if (!pack_scalar())
        return 5;
#endif
    return 0;
}

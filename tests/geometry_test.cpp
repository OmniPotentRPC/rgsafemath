// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// rgsafemath_geometry.hpp against long double products, against matrices that
// are built from known eigenvalues, and against the wrap of
// rgsafemath_lanes.hpp.

#include <rgsafemath_geometry.hpp>
#include <rgsafemath_lanes.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

namespace geometry = rgsafemath::geometry;
using Long = long double;

namespace {

constexpr double kUnit = 0x1p-53;

// Most sums of the header have no guard, and the compiler can fuse the same sum in another way at
// each call.
#if defined(__SSE2__) && !defined(__FMA__) && !defined(__FMA4__) && !defined(__AVX512F__)
constexpr bool kFuses = false;
#else
constexpr bool kFuses = true;
#endif

struct Draw {
    std::uint64_t state = 20261229;
    double operator()(double scale) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return scale * (static_cast<double>(state >> 11) * 0x1p-52 - 1.0);
    }
};

bool vectors(Draw &draw) {
    for (int turn = 0; turn < 20000; ++turn) {
        double a[3], b[3], c[3];
        for (int k = 0; k < 3; ++k) {
            a[k] = draw(3.0);
            b[k] = draw(3.0);
            c[k] = draw(3.0);
        }
        double n[3];
        geometry::cross3(a, b, n);
        for (int k = 0; k < 3; ++k) {
            const int i = (k + 1) % 3, j = (k + 2) % 3;
            const Long want = Long(a[i]) * b[j] - Long(a[j]) * b[i];
            const double size = std::fabs(a[i] * b[j]) + std::fabs(a[j] * b[i]);
            CHECK(std::fabs(static_cast<double>(n[k] - want)) <= 3.0 * kUnit * size);
        }
        const geometry::Three byValue = geometry::cross3(a[0], a[1], a[2], b[0], b[1], b[2]);
        const double flatCross = geometry::cross2(a[0], a[1], b[0], b[1]);
        const double flatInner = geometry::inner2(a[0], a[1], b[0], b[1]);
        const double turned = geometry::cross2(a[0], a[1], -b[1], b[0]);
        CHECK(kFuses || (byValue.x == n[0] && byValue.y == n[1] && byValue.z == n[2]));
        CHECK(kFuses || (flatCross == n[2] && flatInner == turned));
        CHECK(std::fabs(byValue.x - n[0]) + std::fabs(byValue.y - n[1]) +
                  std::fabs(byValue.z - n[2]) + std::fabs(flatCross - n[2]) +
                  std::fabs(flatInner - turned) <=
              5.0 * 6.0 * kUnit * 18.0);
        const Long flat = Long(a[0]) * a[0] + Long(a[1]) * a[1];
        CHECK(std::fabs(static_cast<double>(geometry::squared2(a[0], a[1]) - flat)) <=
              2.1 * kUnit * 18.0);
        CHECK(std::fabs(geometry::norm2(a[0], a[1]) - static_cast<double>(std::sqrt(flat))) <=
              3.0 * kUnit * 4.3);
        CHECK(geometry::root(n[0] * n[0]) == std::sqrt(n[0] * n[0]));

        const Long dot = Long(a[0]) * b[0] + Long(a[1]) * b[1] + Long(a[2]) * b[2];
        CHECK(std::fabs(static_cast<double>(geometry::dot3(a, b) - dot)) <= 3.1 * kUnit * 27.0);
        CHECK(std::fabs(geometry::norm3(a[0], a[1], a[2]) - std::sqrt(geometry::dot3(a, a))) <=
              4.0 * kUnit * 6.0);

        const double length = std::sqrt(geometry::dot3(b, b));
        const double u[3] = {b[0] / length, b[1] / length, b[2] / length};
        double along[3], across[3];
        geometry::project3(a, u, along);
        geometry::reject3(a, u, across);
        for (int k = 0; k < 3; ++k)
            CHECK(std::fabs(along[k] + across[k] - a[k]) <= 8.0 * kUnit * 6.0);
        CHECK(std::fabs(geometry::dot3(across, u)) <= 16.0 * kUnit * 6.0);
        double back[3];
        geometry::move_along3(across, geometry::dot3(a, u), u, back);
        for (int k = 0; k < 3; ++k) CHECK(std::fabs(back[k] - a[k]) <= 8.0 * kUnit * 6.0);

        double sum[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
        geometry::add_outer3(sum, a, b);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const Long want = Long(a[i]) * b[j] + (i == j ? 1 : 0);
                CHECK(std::fabs(static_cast<double>(sum[i][j] - want)) <=
                      2.0 * kUnit * (1.0 + std::fabs(a[i] * b[j])));
            }
        }

        const double m[3][3] = {{a[0], a[1], a[2]}, {b[0], b[1], b[2]}, {c[0], c[1], c[2]}};
        double inverse[3][3];
        const double det = geometry::invert3(m, inverse);
        CHECK(std::fabs(det - geometry::triple3(a, b, c)) <= 64.0 * kUnit * 27.0);
        if (std::fabs(det) > 0.5) {
            for (int i = 0; i < 3; ++i) {
                double row[3], turned[3];
                geometry::apply3(inverse, m[i], row);
                geometry::apply_transposed3(inverse, m[i], turned);
                for (int k = 0; k < 3; ++k)
                    CHECK(std::fabs(turned[k] - (i == k ? 1.0 : 0.0)) <= 1e-12);
                for (int k = 0; k < 3; ++k) {
                    const double alone = geometry::dot3(inverse[k], m[i]);
                    CHECK(kFuses ? std::fabs(row[k] - alone) <= 1e-12 : row[k] == alone);
                }
            }
        }
    }
    return true;
}

bool cells(Draw &draw) {
    const geometry::LowerCell cell = {11.0, 13.0, 17.0, 3.1, -2.2, 4.4};
    for (int turn = 0; turn < 20000; ++turn) {
        const double raw[3] = {draw(60.0), draw(60.0), draw(60.0)};
        double v[3] = {raw[0], raw[1], raw[2]};
        cell.to_fractions(v);
        cell.from_fractions(v);
        for (int k = 0; k < 3; ++k) CHECK(std::fabs(v[k] - raw[k]) <= 1e-13);
        const double other[3] = {draw(60.0), draw(60.0), draw(60.0)};
        const geometry::Three one = cell.fractions(raw[0], raw[1], raw[2]);
        const geometry::Three two = cell.fractions(other[0], other[1], other[2]);
        const geometry::Three gap =
            cell.fraction_gap(raw[0], raw[1], raw[2], other[0], other[1], other[2]);
        CHECK(std::fabs(gap.x - (one.x - two.x)) <= 32.0 * kUnit * 12.0);
        CHECK(std::fabs(gap.y - (one.y - two.y)) <= 32.0 * kUnit * 12.0);
        CHECK(std::fabs(gap.z - (one.z - two.z)) <= 32.0 * kUnit * 12.0);
        CHECK(gap.x == one.x - two.x && gap.y == one.y - two.y && gap.z == one.z - two.z);
        const geometry::Three back = cell.cartesian(one.x, one.y, one.z);
        CHECK(std::fabs(back.x - raw[0]) + std::fabs(back.y - raw[1]) +
                  std::fabs(back.z - raw[2]) <=
              3e-13);
        double w[3] = {raw[0], raw[1], raw[2]};
        cell.wrap(w);
        // The difference is a whole number of edge vectors, and the length is the least of all
        // images when it is inside the ball of half the smallest width.
        double shift[3] = {raw[0] - w[0], raw[1] - w[1], raw[2] - w[2]};
        cell.to_fractions(shift);
        for (int k = 0; k < 3; ++k) CHECK(std::fabs(shift[k] - std::round(shift[k])) <= 1e-13);
        const double square = geometry::dot3(w, w);
        if (square >= 4.9 * 4.9)
            continue;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                for (int k = -2; k <= 2; ++k) {
                    double step[3] = {double(i), double(j), double(k)};
                    cell.from_fractions(step);
                    const double x = w[0] + step[0], y = w[1] + step[1], z = w[2] + step[2];
                    CHECK(geometry::squared3(x, y, z) >= square * (1.0 - 1e-13));
                }
            }
        }
    }
    return true;
}

// Q diag(d) Q^T in long double, for a random rotation Q made of plane turns.
template <int N> void build(const Long (&d)[N], Draw &draw, double (&a)[N][N]) {
    Long q[N][N];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) q[i][j] = i == j ? 1.0L : 0.0L;
    }
    for (int turn = 0; turn < 3; ++turn) {
        for (int p = 0; p < N - 1; ++p) {
            for (int r = p + 1; r < N; ++r) {
                const Long angle = draw(3.0);
                const Long c = std::cos(angle), s = std::sin(angle);
                for (int k = 0; k < N; ++k) {
                    const Long x = q[p][k], y = q[r][k];
                    q[p][k] = c * x - s * y;
                    q[r][k] = s * x + c * y;
                }
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            Long sum = 0.0L;
            for (int k = 0; k < N; ++k) sum += d[k] * q[k][i] * q[k][j];
            a[i][j] = a[j][i] = static_cast<double>(sum);
        }
    }
}

template <int N> bool system(const Long (&d)[N], double scale, Draw &draw) {
    double a[N][N], copy[N][N], value[N], vector[N][N];
    build(d, draw, a);
    double size = 0.0;
    for (int i = 0; i < N; ++i) {
        size = std::max(size, std::fabs(static_cast<double>(d[i])));
        for (int j = 0; j < N; ++j) {
            a[i][j] *= scale;
            copy[i][j] = a[i][j];
        }
    }
    const int sweeps = geometry::symmetric_eigen(a, value, vector);
    CHECK(sweeps < 10);
    double want[N];
    for (int i = 0; i < N; ++i) want[i] = static_cast<double>(d[i]);
    std::sort(want, want + N);
    const int top = geometry::largest_of(value);
    CHECK(std::fabs(value[top] / scale - want[N - 1]) <= 40.0 * kUnit * size);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double overlap = 0.0, image = 0.0;
            for (int k = 0; k < N; ++k) {
                overlap += vector[i][k] * vector[j][k];
                image += copy[j][k] / scale * vector[i][k];
            }
            CHECK(std::fabs(overlap - (i == j ? 1.0 : 0.0)) <= 40.0 * kUnit);
            CHECK(std::fabs(image - value[i] / scale * vector[i][j]) <= 60.0 * kUnit * size);
        }
    }
    std::sort(value, value + N);
    for (int i = 0; i < N; ++i) CHECK(std::fabs(value[i] / scale - want[i]) <= 40.0 * kUnit * size);
    return true;
}

// The compiler can fuse a product only where no other use of it is left. Each function is on its
// own, so that the checks below add none.
#define ALONE __attribute__((noinline)) static
namespace alone {
using geometry::LowerCell;
using geometry::Three;
ALONE Three fractions(const LowerCell &cell, const double *v) {
    return cell.fractions(v[0], v[1], v[2]);
}
ALONE Three fractions_of(const LowerCell &cell, const double *p, const double *q) {
    return cell.fractions(p[0] * q[0], p[1] * q[1], p[2] * q[2]);
}
ALONE Three gap(const LowerCell &cell, const double *p, const double *q) {
    return cell.fraction_gap(p[0], p[1], p[2], q[0], q[1], q[2]);
}
ALONE Three cartesian(const LowerCell &cell, const Three &s) {
    return cell.cartesian(s.x, s.y, s.z);
}
ALONE double height(const LowerCell &cell, const Three &s, double above) {
    return cell.cartesian(s.x, s.y, s.z).z + above;
}
ALONE double squared(const double *v) { return geometry::squared3(v[0], v[1], v[2]); }
ALONE double length(const double *v) { return geometry::norm3(v[0], v[1], v[2]); }
} // namespace alone

double apart(double x) {
    volatile double v = x;
    return v;
}

bool equal(const geometry::Three &a, const geometry::Three &b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

// Every product rounds before it enters a sum, with and without fused instructions.
bool products_round(Draw &draw) {
    const geometry::LowerCell cell = {11.3, 13.1, 17.7, 3.1, -2.2, 4.4};
    const auto fractions = [&cell](double x, double y, double z) {
        const double c = apart(z / cell.lz);
        const double b = apart(apart(y - apart(cell.yz * c)) / cell.ly);
        const double a = apart(apart(x - apart(cell.xy * b)) - apart(cell.xz * c));
        return geometry::Three{apart(a / cell.lx), b, c};
    };
    const auto cartesian = [&cell](const geometry::Three &s) {
        const double x = apart(apart(cell.lx * s.x) + apart(cell.xy * s.y));
        return geometry::Three{apart(x + apart(cell.xz * s.z)),
                               apart(apart(cell.ly * s.y) + apart(cell.yz * s.z)),
                               apart(cell.lz * s.z)};
    };
    for (int turn = 0; turn < 20000; ++turn) {
        const double p[3] = {draw(9.0), draw(9.0), draw(9.0)};
        const double q[3] = {draw(9.0), draw(9.0), draw(9.0)};
        const geometry::Three one = fractions(p[0], p[1], p[2]);
        const geometry::Three two = fractions(q[0], q[1], q[2]);
        CHECK(equal(alone::fractions(cell, p), one));
        CHECK(equal(alone::fractions_of(cell, p, q),
                    fractions(apart(p[0] * q[0]), apart(p[1] * q[1]), apart(p[2] * q[2]))));
        CHECK(equal(alone::gap(cell, p, q), {one.x - two.x, one.y - two.y, one.z - two.z}));
        const geometry::Three s = {draw(1.0), draw(1.0), draw(1.0)};
        const geometry::Three v = cartesian(s);
        CHECK(equal(alone::cartesian(cell, s), v));
        CHECK(alone::height(cell, s, p[0]) == apart(v.z + p[0]));
        const double square =
            apart(apart(apart(p[0] * p[0]) + apart(p[1] * p[1])) + apart(p[2] * p[2]));
        CHECK(alone::squared(p) == square && alone::length(p) == std::sqrt(square));
    }
    return true;
}

// The scalar steps have the bits of the pair loop in a tilted cell.
bool lanes_agree(Draw &draw) {
    constexpr int n = 61;
    const geometry::LowerCell cell = {11.3, 13.1, 17.7, 3.1, -2.2, 4.4};
    const rgsafemath::lanes::Cell wide = {cell.lx, cell.ly, cell.lz, true, cell.xy,
                                          cell.xz, cell.yz, 0.0,     0.0,  0.0};
    for (int turn = 0; turn < 500; ++turn) {
        const double at[3] = {draw(20.0), draw(20.0), draw(20.0)};
        double to[3][n], d[3][n], square[n];
        for (auto &row : to)
            for (double &v : row) v = draw(20.0);
        rgsafemath::lanes::wrap(wide, at[0], at[1], at[2], to[0], to[1], to[2], n, d[0], d[1], d[2],
                                square);
        for (int i = 0; i < n; ++i) {
            const double point[3] = {to[0][i], to[1][i], to[2][i]};
            geometry::Three s = alone::gap(cell, at, point);
            s = {s.x - std::round(s.x), s.y - std::round(s.y), s.z - std::round(s.z)};
            const geometry::Three v = alone::cartesian(cell, s);
            CHECK(v.x == d[0][i] && v.y == d[1][i] && v.z == d[2][i]);
            const double part[3] = {v.x, v.y, v.z};
            CHECK(alone::squared(part) == square[i]);
        }
    }
    return true;
}

bool eigensystems(Draw &draw) {
    for (int turn = 0; turn < 4000; ++turn) {
        const Long three[3] = {draw(5.0), draw(5.0), draw(5.0)};
        const Long four[4] = {draw(5.0), draw(5.0), draw(5.0), draw(5.0)};
        // Two eigenvalues that are equal or nearly so, and one that is zero.
        const Long pair[3] = {2.0L, 1.0L, 1.0L + 1e-9L * draw(1.0)};
        const Long same[4] = {1.0L, 1.0L, -3.0L, 0.0L};
        for (const double scale : {1.0, 0x1p-900, 0x1p900}) {
            CHECK(system(three, scale, draw) && system(four, scale, draw));
            CHECK(system(pair, scale, draw) && system(same, scale, draw));
        }
    }
    // The eigenvalues of [[1, e], [e, e^2 + e^2 d]] keep their digits: the determinant of the
    // exact matrix is e^2 d and the trace is 1 + e^2 (1 + d).
    for (const double e : {1e-3, 1e-8, 1e-30}) {
        const double d = 0.25;
        double a[2][2] = {{1.0, e}, {e, e * e * (1.0 + d)}};
        const Long trace = Long(a[0][0]) + a[1][1];
        const Long det = Long(a[0][0]) * a[1][1] - Long(e) * e;
        const Long high = (trace + std::sqrt(trace * trace - 4.0L * det)) / 2.0L;
        const double low = static_cast<double>(det / high);
        double value[2], vector[2][2];
        geometry::symmetric_eigen(a, value, vector);
        CHECK(std::fabs(std::min(value[0], value[1]) - low) <= 32.0 * kUnit * low);
    }
    // One sweep turns every pair once, so it leaves the eigenvalues of a nearly diagonal matrix
    // within the square of what was off the diagonal.
    {
        const double off = 1e-5;
        double a[3][3] = {{3.0, off, -off}, {off, 2.0, off}, {-off, off, 1.0}}, value[3],
               vector[3][3];
        CHECK(geometry::symmetric_eigen(a, value, vector, 1) == 1);
        double b[3][3] = {{3.0, off, -off}, {off, 2.0, off}, {-off, off, 1.0}}, full[3];
        CHECK(geometry::symmetric_eigen(b, full, vector) > 1);
        for (int k = 0; k < 3; ++k) CHECK(std::fabs(value[k] - full[k]) <= 4.0 * off * off);
    }
    double zero[3][3] = {}, value[3], vector[3][3];
    CHECK(geometry::symmetric_eigen(zero, value, vector) == 0);
    CHECK(value[0] == 0.0 && value[1] == 0.0 && value[2] == 0.0 && vector[1][1] == 1.0);
    double bad[3][3] = {
        {1.0, 0.0, 0.0}, {0.0, std::numeric_limits<double>::infinity(), 0.0}, {0.0, 0.0, 1.0}};
    geometry::symmetric_eigen(bad, value, vector);
    CHECK(std::isnan(value[0]) && std::isnan(vector[2][2]));
    return true;
}

// A frame turned by a known quaternion gives that quaternion back.
bool rotations(Draw &draw) {
    for (int turn = 0; turn < 4000; ++turn) {
        double q[4] = {draw(1.0), draw(1.0), draw(1.0), draw(1.0)};
        double size = 0.0;
        for (const double v : q) size += v * v;
        if (size < 0.1)
            continue;
        for (double &v : q) v /= std::sqrt(size);
        double r[3][3];
        geometry::quaternion_matrix(q, r);
        double from_matrix[4], turned = 0.0;
        geometry::matrix_quaternion(r, from_matrix);
        for (int i = 0; i < 4; ++i) turned += q[i] * from_matrix[i];
        CHECK(std::fabs(std::fabs(turned) - 1.0) <= 32.0 * kUnit);
        for (int i = 0; i < 4; ++i)
            CHECK(std::fabs(from_matrix[i] - (turned > 0.0 ? q[i] : -q[i])) <= 32.0 * kUnit);
        double h[3][3] = {};
        for (int point = 0; point < 6; ++point) {
            const double from[3] = {draw(2.0), draw(2.0), draw(2.0)};
            double to[3];
            geometry::apply3(r, from, to);
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) h[i][j] += from[i] * to[j];
            }
        }
        double k[4][4], value[4], vector[4][4];
        geometry::horn_matrix(h, k);
        geometry::symmetric_eigen(k, value, vector);
        const int best = geometry::largest_of(value);
        double overlap = 0.0;
        for (int i = 0; i < 4; ++i) overlap += q[i] * vector[best][i];
        double other[3][3];
        geometry::quaternion_matrix(vector[best], other);
        CHECK(std::fabs(std::fabs(overlap) - 1.0) <= 1e-13);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) CHECK(std::fabs(r[i][j] - other[i][j]) <= 1e-11);
        }
    }
    return true;
}

} // namespace

int main() {
#if defined(__FMA__) && defined(__x86_64__)
    // One build of this file has the instruction in all of its code.
    if (!__builtin_cpu_supports("fma")) return 77;
#endif
    Draw draw;
    return vectors(draw) && cells(draw) && products_round(draw) && lanes_agree(draw) &&
                   eigensystems(draw) && rotations(draw)
               ? 0
               : 1;
}

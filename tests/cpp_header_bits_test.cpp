// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
// The code that the C++ headers compile into a caller gives the bits of the
// library, whatever compiler flags the caller uses.
// Three references check that. No flag of this unit can change one of them:
// the functions of the compiled library, exact sums of products from the
// library, and digests that hold for every compiler and CPU.
// scripts/header_bits_test.sh builds this file with many sets of flags.
#include "rgsafemath.hpp"
#include "rgsafemath_eigen.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace {

std::uint64_t bits_of(double x) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof bits);
    return bits;
}

double from_bits(std::uint64_t bits) {
    double x = 0.0;
    std::memcpy(&x, &bits, sizeof x);
    return x;
}

/// Doubles from integer arithmetic, so that every build has the same inputs.
class Inputs {
public:
    std::uint64_t next() {
        state_ += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    /// Either sign, and an exponent from `low` to `high`.
    double value(int low, int high) {
        const std::uint64_t exponent =
            static_cast<std::uint64_t>(1023 + low) + next() % static_cast<std::uint64_t>(high - low + 1);
        return from_bits((next() & 0x800fffffffffffffULL) | (exponent << 52));
    }
    /// A pair with `|lo|` of at most half a unit in the last place of `hi`.
    rgsafemath::dd64 pair(int low, int high) {
        const double hi = value(low, high);
        const int exponent = static_cast<int>((bits_of(hi) >> 52) & 0x7ff) - 1023;
        return {hi, value(exponent - 70, exponent - 54)};
    }

private:
    std::uint64_t state_ = 1;
};

/// Counts the checks of each function that differ from the reference.
class Report {
public:
    void holds(const char *name, bool ok, double got, double want) {
        Group &group = find(name);
        ++group.checks;
        if (ok) {
            return;
        }
        if (group.failures++ == 0) {
            std::printf(
                "%s: got %016llx, want %016llx\n", name, static_cast<unsigned long long>(bits_of(got)),
                static_cast<unsigned long long>(bits_of(want)));
        }
    }
    void same(const char *name, double got, double want) { holds(name, bits_of(got) == bits_of(want), got, want); }
    int finish() const {
        int bad = 0;
        for (const Group &group : groups_) {
            std::printf("%-26s %7ld checks, %7ld differ\n", group.name, group.checks, group.failures);
            bad += group.failures != 0;
        }
        std::printf("%s\n", bad == 0 ? "PASSED" : "FAILED");
        return bad == 0 ? 0 : 1;
    }

private:
    struct Group {
        const char *name;
        long checks;
        long failures;
    };
    Group &find(const char *name) {
        for (Group &group : groups_) {
            if (std::strcmp(group.name, name) == 0) {
                return group;
            }
        }
        groups_.push_back({name, 0, 0});
        return groups_.back();
    }
    std::vector<Group> groups_;
};

/// FNV-1a over the bytes of the results.
class Digest {
public:
    void add(double x) {
        const std::uint64_t bits = bits_of(x);
        for (int shift = 0; shift < 64; shift += 8) {
            hash_ = (hash_ ^ ((bits >> shift) & 0xff)) * 0x100000001b3ULL;
        }
    }
    std::uint64_t value() const { return hash_; }

private:
    std::uint64_t hash_ = 0xcbf29ce484222325ULL;
};

constexpr std::size_t kLongest = 40;

void fill(Inputs &in, double *x, std::size_t n, int low, int high) {
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = in.value(low, high);
    }
}

void error_free(Report &report) {
    Inputs in;
    for (int i = 0; i < 20000; ++i) {
        const double a = in.value(-60, 60);
        const double b = in.value(-60, 60);
        const auto s = rgsafemath::two_sum_inline(a, b);
        const auto s_want = rgsafemath_two_sum(a, b);
        report.same("two_sum_inline", s.hi, s_want.hi);
        report.same("two_sum_inline", s.lo, s_want.lo);
        const auto p = rgsafemath::two_prod_fma_inline(a, b);
        const auto p_want = rgsafemath_two_prod_fma(a, b);
        report.same("two_prod_fma_inline", p.hi, p_want.hi);
        report.same("two_prod_fma_inline", p.lo, p_want.lo);
    }
}

void accumulator(Report &report) {
    Inputs in;
    for (int round = 0; round < 200; ++round) {
        rgsafemath::Sum2 got[2];
        rgsafemath_sum2_t want[2] = {rgsafemath_sum2_init(), rgsafemath_sum2_init()};
        for (int i = 0; i < 64; ++i) {
            const double a = in.value(-40, 40);
            const double b = in.value(-40, 40);
            got[i % 2].add(a);
            rgsafemath_sum2_add(&want[i % 2], a);
            got[i % 2].add_prod(a, b);
            rgsafemath_sum2_add_prod(&want[i % 2], a, b);
            report.same("Sum2", got[i % 2].raw_sum(), want[i % 2].sum);
            report.same("Sum2", got[i % 2].raw_comp(), want[i % 2].comp);
        }
        got[0].merge(got[1]);
        rgsafemath_sum2_merge(&want[0], want[1]);
        report.same("Sum2", got[0].value(), rgsafemath_sum2_value(want[0]));
    }
}

/// Lengths that the compiler does not know.
void runtime_lengths(Report &report) {
    Inputs in;
    double x[kLongest];
    double y[kLongest];
    for (int round = 0; round < 400; ++round) {
        const int spread = round % 4 == 0 ? 300 : 20;
        fill(in, x, kLongest, -spread, spread);
        fill(in, y, kLongest, -spread, spread);
        for (std::size_t n = 0; n <= kLongest; ++n) {
            report.same("dot2", rgsafemath::dot2(x, y, n), rgsafemath_dot2(x, y, n));
        }
        for (std::size_t n = 0; n <= kLongest; ++n) {
            report.same("blue_norm2", rgsafemath::blue_norm2(x, n), rgsafemath_blue_norm2(x, n));
        }
        for (std::size_t n = 0; n <= kLongest; ++n) {
            report.same("dot_plain_simd", rgsafemath::dot_plain_simd(x, y, n), rgsafemath_dot_plain_simd(x, y, n));
        }
        for (std::size_t n = 0; n <= kLongest; ++n) {
            report.same("norm2_plain", rgsafemath::norm2_plain(x, n), rgsafemath_norm2_plain(x, n));
        }
        for (std::size_t n = 0; n <= kLongest; ++n) {
            report.same("dot_plain_masked", rgsafemath::dot_plain_masked(x, y, n), rgsafemath_dot_plain_masked(x, y, n));
        }
        for (std::size_t n = 0; n <= kLongest; ++n) {
            report.same("norm2_plain_masked", rgsafemath::norm2_plain_masked(x, n), rgsafemath_norm2_plain_masked(x, n));
        }
        report.same("dot_plain_unguarded3", rgsafemath::dot_plain_unguarded3(x, y), rgsafemath_dot_plain_unguarded3(x, y));
        report.same("norm2_plain_unguarded3", rgsafemath::norm2_plain_unguarded3(x), rgsafemath_norm2_plain_unguarded3(x));
    }
}

/// Lengths that the compiler knows select other code.
template <std::size_t N>
void constant_length(Report &report, const double *x, const double *y) {
    report.same("constant length", rgsafemath::dot2(x, y, N), rgsafemath_dot2(x, y, N));
    report.same("constant length", rgsafemath::blue_norm2(x, N), rgsafemath_blue_norm2(x, N));
    report.same("constant length", rgsafemath::dot_plain_simd(x, y, N), rgsafemath_dot_plain_simd(x, y, N));
    report.same("constant length", rgsafemath::norm2_plain(x, N), rgsafemath_norm2_plain(x, N));
}

template <std::size_t... N>
void constant_lengths(Report &report, std::index_sequence<N...>) {
    Inputs in;
    double x[kLongest];
    double y[kLongest];
    for (int round = 0; round < 400; ++round) {
        fill(in, x, kLongest, -20, 20);
        fill(in, y, kLongest, -20, 20);
        (constant_length<N>(report, x, y), ...);
    }
}

void short_rows(Report &report) {
    constexpr std::size_t max_rows = 37;
    Inputs in;
    double x[3 * max_rows];
    double y[3 * max_rows];
    double out[max_rows];
    for (int round = 0; round < 100; ++round) {
        fill(in, x, 3 * max_rows, -20, 20);
        fill(in, y, 3 * max_rows, -20, 20);
        for (std::size_t cols = 1; cols <= 3; ++cols) {
            for (std::size_t rows = 1; rows <= max_rows; ++rows) {
                rgsafemath::dot2_rows(x, y, rows, cols, out);
                for (std::size_t r = 0; r < rows; ++r) {
                    report.same("dot2_rows", out[r], rgsafemath_dot2(x + r * cols, y + r * cols, cols));
                }
            }
        }
        for (std::size_t cols = 1; cols <= 3; ++cols) {
            for (std::size_t rows = 1; rows <= max_rows; ++rows) {
                rgsafemath::blue_norm2_rows(x, rows, cols, out);
                for (std::size_t r = 0; r < rows; ++r) {
                    report.same("blue_norm2_rows", out[r], rgsafemath_blue_norm2(x + r * cols, cols));
                }
            }
        }
    }
}

void stencil(Report &report) {
    constexpr std::size_t ny = 9;
    constexpr std::size_t nx = 33;
    constexpr std::uint32_t kPeriodic = 1;
    Inputs in;
    double src[ny * nx];
    double got[ny * nx];
    double want[ny * nx];
    rgsafemath_grid_layout_t layout{};
    layout.dim = 2;
    layout.vector = 0;
    layout.order = 0;
    layout.extent[0] = ny;
    layout.extent[1] = nx;
    layout.extent[2] = 1;
    layout.tile[0] = layout.tile[1] = layout.tile[2] = 1;
    for (int round = 0; round < 20; ++round) {
        fill(in, src, ny * nx, -20, 20);
        rgsafemath::grid_stencil_row_major_2d_periodic(src, got, ny, nx);
        const std::int32_t status =
            rgsafemath_grid_stencil(&layout, src, want, ny * nx, kPeriodic, 0);
        report.holds("grid stencil", status == RGSAFEMATH_OK, status, 0.0);
        for (std::size_t i = 0; i < ny * nx; ++i) {
            report.same("grid stencil", got[i], want[i]);
        }
    }
}

/// The exact sum of the products and terms of `acc`, rounded once.
struct Exact {
    rgsafemath_repro_acc_t acc = rgsafemath_repro_acc_init();
    Exact &term(double x) {
        rgsafemath_repro_acc_add(&acc, x);
        return *this;
    }
    Exact &product(double a, double b) {
        rgsafemath_repro_acc_add_prod(&acc, a, b);
        return *this;
    }
    /// `|this| <= 2^exponent |scale|`, decided on the bits.
    bool below(int exponent, double scale) const {
        const double left = std::fabs(rgsafemath_repro_acc_finalize(&acc));
        const std::uint64_t right = (bits_of(scale) & 0x7fffffffffffffffULL) +
                                    (static_cast<std::uint64_t>(static_cast<std::int64_t>(exponent)) << 52);
        return bits_of(left) <= right;
    }
};

void double_double(Report &report) {
    using rgsafemath::dd64;
    Inputs in;
    Digest sums;
    Digest differences;
    Digest products;
    Digest quotients;
    Digest roots;
    for (int i = 0; i < 20000; ++i) {
        const dd64 a = in.pair(-30, 30);
        const dd64 b = in.pair(-30, 30);
        const dd64 s = a + b;
        sums.add(s.hi);
        sums.add(s.lo);
        report.holds(
            "dd64 error",
            Exact().term(a.hi).term(a.lo).term(b.hi).term(b.lo).term(-s.hi).term(-s.lo).below(-103, s.hi), s.hi, s.lo);
        const dd64 d = a - b;
        differences.add(d.hi);
        differences.add(d.lo);
        report.holds(
            "dd64 error",
            Exact().term(a.hi).term(a.lo).term(-b.hi).term(-b.lo).term(-d.hi).term(-d.lo).below(-103, d.hi), d.hi, d.lo);
        const dd64 p = a * b;
        products.add(p.hi);
        products.add(p.lo);
        report.holds(
            "dd64 error",
            Exact()
                .product(a.hi, b.hi)
                .product(a.hi, b.lo)
                .product(a.lo, b.hi)
                .product(a.lo, b.lo)
                .term(-p.hi)
                .term(-p.lo)
                .below(-103, p.hi),
            p.hi, p.lo);
        const dd64 q = a / b;
        quotients.add(q.hi);
        quotients.add(q.lo);
        report.holds(
            "dd64 error",
            Exact()
                .term(a.hi)
                .term(a.lo)
                .product(-q.hi, b.hi)
                .product(-q.hi, b.lo)
                .product(-q.lo, b.hi)
                .product(-q.lo, b.lo)
                .below(-101, a.hi),
            q.hi, q.lo);
        const dd64 square = a.hi < 0.0 ? -a : a;
        const dd64 r = sqrt(square);
        roots.add(r.hi);
        roots.add(r.lo);
        report.holds(
            "dd64 error",
            Exact()
                .term(square.hi)
                .term(square.lo)
                .product(-r.hi, r.hi)
                .product(-r.hi, r.lo)
                .product(-r.lo, r.hi)
                .product(-r.lo, r.lo)
                .below(-100, square.hi),
            r.hi, r.lo);
    }
    // Digests of a build without optimization and without contracted products.
    report.same("dd64 digests", from_bits(sums.value()), from_bits(0xf6889e6a6c659950ULL));
    report.same("dd64 digests", from_bits(differences.value()), from_bits(0x0fcc3ba4d43e166dULL));
    report.same("dd64 digests", from_bits(products.value()), from_bits(0xfda12efdcd1f08e3ULL));
    report.same("dd64 digests", from_bits(quotients.value()), from_bits(0xf2002c90362556f3ULL));
    report.same("dd64 digests", from_bits(roots.value()), from_bits(0xf87f4f95f2d08e83ULL));
}

void intervals(Report &report) {
    using rgsafemath::Interval;
    // Compare encodings so that signed zeros and subnormals stay visible
    // even if the calling program flushes small arithmetic results to zero.
    const auto neighbours = [&report](std::uint64_t x, std::uint64_t down, std::uint64_t up) {
        report.same("Interval down", Interval::down(from_bits(x)), from_bits(down));
        report.same("Interval up", Interval::up(from_bits(x)), from_bits(up));
    };
    constexpr std::uint64_t sign = 0x8000000000000000ULL;
    constexpr std::uint64_t inf = 0x7ff0000000000000ULL;
    constexpr std::uint64_t one = 0x3ff0000000000000ULL;
    neighbours(0, sign | 1, 1);
    neighbours(sign, sign | 1, 1);
    neighbours(1, 0, 2);
    neighbours(sign | 1, sign | 2, sign);
    neighbours(one, one - 1, one + 1);
    neighbours(sign | one, sign | (one + 1), sign | (one - 1));
    neighbours(inf - 1, inf - 2, inf);
    neighbours(sign | (inf - 1), sign | inf, sign | (inf - 2));
    neighbours(inf, inf - 1, inf);
    neighbours(sign | inf, sign | inf, sign | (inf - 1));
    constexpr std::uint64_t nan = 0x7ff8000000000042ULL;
    neighbours(nan, nan, nan);
    Inputs in;
    const auto encloses = [&report](const Interval &r, double a, double b, bool product) {
        for (const double end : {r.lo, r.hi}) {
            Exact exact;
            if (product) {
                exact.product(a, b);
            } else {
                exact.term(a).term(b);
            }
            const double distance = rgsafemath_repro_acc_finalize(&exact.term(-end).acc);
            const bool negative = (bits_of(distance) >> 63) != 0;
            report.holds("Interval", bits_of(end) == bits_of(r.lo) ? !negative : negative, r.lo, r.hi);
        }
    };
    for (int i = 0; i < 20000; ++i) {
        const double a = in.value(-30, 30);
        const double b = in.value(-30, 30);
        encloses(Interval(a) + Interval(b), a, b, false);
        encloses(Interval(a) - Interval(b), a, -b, false);
        encloses(Interval(a) * Interval(b), a, b, true);
        encloses((Interval(a) / Interval(b)) * Interval(b) + Interval(-a) + Interval(a), a, 0.0, false);
    }
}

#if defined(__AVX__)
/// A caller may keep vectors in registers over a kernel that the header inlines.
void live_registers(Report &report) {
    Inputs in;
    double x[32];
    fill(in, x, 32, -20, 20);
    __m256d kept = _mm256_setzero_pd();
    const __m256d step = _mm256_setr_pd(1.0, 2.0, 3.0, 4.0);
    double norms = 0.0;
    double dots = 0.0;
    for (int i = 0; i < 64; ++i) {
        kept = _mm256_add_pd(kept, step);
        norms = rgsafemath::norm2_plain(x, 16);
        kept = _mm256_add_pd(kept, step);
        dots = rgsafemath::dot_plain_simd(x, x + 8, 24);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, kept);
    report.same("vectors kept in registers", norms, rgsafemath_norm2_plain(x, 16));
    report.same("vectors kept in registers", dots, rgsafemath_dot_plain_simd(x, x + 8, 24));
    for (int lane = 0; lane < 4; ++lane) {
        report.same("vectors kept in registers", lanes[lane], 128.0 * (lane + 1));
    }
}
#endif

} // namespace

int main() {
    Report report;
    error_free(report);
    accumulator(report);
    runtime_lengths(report);
    constant_lengths(report, std::make_index_sequence<kLongest>());
    short_rows(report);
    stencil(report);
    double_double(report);
    intervals(report);
#if defined(__AVX__)
    live_registers(report);
#endif
    return report.finish();
}

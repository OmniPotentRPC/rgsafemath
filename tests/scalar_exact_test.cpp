// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include <rgsafemath_exact.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, #condition); return 1; \
} } while (false)

using rgsafemath::ExactSum;
using rgsafemath::ExactTripleSum;

template<class Sum>
Sum reduce(Sum first, Sum second) {
    std::array<std::int64_t, Sum::kReductionWords> x{}, y{};
    first.packReduction(x.data());
    second.packReduction(y.data());
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    // Replace both the finite part and the exceptional state.
    second.add(std::numeric_limits<double>::infinity());
    second.assignReduction(x.data());
    return second;
}

int certified_dots() {
    using rgsafemath::portable::repro_dot;
    using rgsafemath::portable::try_certified_dot;
    double result = -123.0;
    const double a[] = {0x1.0000000000001p0, 1.5};
    const double b[] = {0x1.0000000000001p0, 2.0};
    CHECK(!try_certified_dot(a, b, 2, result));
    CHECK(result == -123.0);
    CHECK(repro_dot(a, b, 2) == 0x1.0000000000001p2);
    CHECK(!try_certified_dot(nullptr, b, 1, result));
    CHECK(!try_certified_dot(a, b, std::numeric_limits<std::size_t>::max(), result));
    const double wide[] = {0x1p-401, 0x1p401};
    CHECK(!try_certified_dot(wide, b, 2, result));
    const double bad[] = {std::numeric_limits<double>::infinity(), 0.0};
    CHECK(!try_certified_dot(bad, a, 2, result));
    CHECK(result == -123.0);
    const int mode = std::fegetround();
    CHECK(std::fesetround(FE_DOWNWARD) == 0);
    const bool accepted = try_certified_dot(a, b, 1, result);
    CHECK(std::fesetround(mode) == 0);
    CHECK(!accepted && result == -123.0);
    CHECK(try_certified_dot(nullptr, nullptr, 0, result) && result == 0.0);

    // At either sign of a power of two, the inner midpoint is closer.
    for (double sign : {-1.0, 1.0}) {
        const double unit[] = {sign, -sign, sign};
        const double inner[] = {1.0, 0x1p-54, 0.0};
        const double outer[] = {1.0, 0.0, 0x1p-53};
        CHECK(!try_certified_dot(unit, inner, 3, result));
        CHECK(!try_certified_dot(unit, outer, 3, result));
        CHECK(repro_dot(unit, inner, 3) == sign);
        CHECK(repro_dot(unit, outer, 3) == sign);
    }

    // Every prefix exercises a different lane boundary or remainder.
    std::array<double, 261> x{}, y{};
    rgsafemath::ExactAccumulator<2> exact;
    unsigned hits = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = (static_cast<int>((i * 571) % 1051) - 525) / 73.0;
        y[i] = (static_cast<int>((i * 859) % 1129) - 564) / 29.0;
        exact.addProduct(x[i], y[i]);
        result = -123.0;
        if (try_certified_dot(x.data(), y.data(), i + 1, result)) {
            CHECK(result == exact.value());
            ++hits;
        } else {
            CHECK(result == -123.0);
        }
        CHECK(repro_dot(x.data(), y.data(), i + 1) == exact.value());
    }
    CHECK(hits > 0);
    return 0;
}

int main() {
    CHECK(certified_dots() == 0);
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    constexpr double big = std::numeric_limits<double>::max();
    constexpr double inf = std::numeric_limits<double>::infinity();
    std::array<double, 5> values = {-big, -0x1p500, tiny, 0x1p500, big};
    do {
        CHECK(rgsafemath::portable::repro_sum(values.data(), values.size()) == tiny);
        for (unsigned cut = 0; cut <= values.size(); ++cut) {
            ExactSum left, right;
            for (unsigned i = 0; i < values.size(); ++i)
                (i < cut ? left : right).add(values[i]);
            CHECK(reduce(left, right).value() == tiny);
            left.merge(right);
            CHECK(left.value() == tiny);
        }
    } while (std::next_permutation(values.begin(), values.end()));
    const double x[] = {big, tiny, -big, tiny};
    const double y[] = {big, 0.5, big, 0.5};
    CHECK(rgsafemath::portable::repro_dot(x, y, 4) == tiny);

    using Values = rgsafemath::ExactAccumulator<1>;
    using Pairs = rgsafemath::ExactAccumulator<2>;
    static_assert(Values::kReductionWords < Pairs::kReductionWords);
    static_assert(Pairs::kReductionWords < ExactSum::kReductionWords);
    Values v, w;
    v.add(big);
    v.add(tiny);
    w.add(-big);
    CHECK(reduce(v, w).value() == tiny);
    w.add(-2 * tiny);
    CHECK(reduce(v, w).value() == -tiny);
    Values subnormal;
    subnormal.add(std::numeric_limits<double>::min());
    subnormal.add(-tiny);
    CHECK(subnormal.value() == 0x0.fffffffffffffp-1022);
    subnormal.add(tiny);
    CHECK(subnormal.value() == std::numeric_limits<double>::min());
    Values doubling;
    doubling.add(big);
    for (int i = 0; i < 63; ++i) doubling.merge(doubling);
    CHECK(doubling.value() == inf);

    Pairs first, second;
    first.addSquare(big);
    second.addProduct(-big, big);
    first.addProduct(0.5, tiny);
    second.addProduct(tiny, tiny);
    CHECK(reduce(first, second).value() == tiny);

    ExactSum a, b;
    a.addSquare(big);
    b.addSquare(big, true);
    a.addProduct(-tiny, 0.5);
    CHECK(std::signbit(reduce(a, b).value()));
    CHECK(reduce(a, b).value() == 0.0);
    b.addProduct(-tiny, tiny);
    CHECK(reduce(a, b).value() == -tiny);
    a.add(tiny);
    CHECK(reduce(a, b).value() == 0.0);
    b.addProduct(tiny, tiny);
    b.add(tiny);
    CHECK(reduce(a, b).value() == 2 * tiny);

    ExactTripleSum high, low;
    high.addTripleProduct(big, big, big);
    low.addTripleProduct(-big, big, big);
    high.addProduct(tiny, 0.5);
    CHECK(reduce(high, low).value() == 0.0);
    low.addTripleProduct(tiny, tiny, tiny);
    CHECK(reduce(high, low).value() == tiny);
    low.addTripleProduct(-tiny, 2 * tiny, tiny);
    CHECK(reduce(high, low).value() == 0.0);

    // The terms on opposite sides of a partition have unequal magnitude.
    // Their sum is positive and decides the rounding of the half-ulp tie.
    ExactSum above, below;
    above.add(1.0);
    above.add(0x1p-53);
    above.addTripleProduct(tiny, tiny, 2 * tiny);
    below.addTripleProduct(-tiny, tiny, tiny);
    CHECK(reduce(above, below).value() == 0x1.0000000000001p0);
    above.merge(below);
    CHECK(above.value() == 0x1.0000000000001p0);
    above.addTripleProduct(-tiny, tiny, tiny);
    CHECK(above.value() == 1.0);

    ExactSum tie;
    tie.add(1.0);
    tie.add(0x1p-53);
    CHECK(tie.value() == 1.0);
    tie.addProduct(tiny, tiny);
    CHECK(tie.value() == 0x1.0000000000001p0);
    ExactSum large;
    large.add(big);
    large.add(0x1p970);
    CHECK(large.value() == inf);
    large.add(-tiny);
    CHECK(large.value() == big);

    ExactSum plus, minus, nan;
    plus.add(inf);
    minus.add(-inf);
    nan.addProduct(inf, 0.0);
    CHECK(reduce(plus, a).value() == inf);
    CHECK(reduce(minus, b).value() == -inf);
    CHECK(std::isnan(reduce(plus, minus).value()));
    CHECK(std::isnan(reduce(a, nan).value()));
    return 0;
}

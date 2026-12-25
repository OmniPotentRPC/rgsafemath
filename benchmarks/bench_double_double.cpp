#include "rgsafemath_eigen.hpp"
#include <qd/dd_real.h>
#include <qd/fpu.h>
#ifndef __clang__
#include <boost/multiprecision/float128.hpp>
#endif
#include "dznl/MultiFloat.hpp"
#include <mpfr.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
using Clock = std::chrono::steady_clock;
using RG = rgsafemath::dd64;
using MF = dznl::MultiFloat<double, 2>;
#ifndef __clang__
using F128 = boost::multiprecision::float128;
#else
using F128 = double;
#endif
static constexpr size_t N = 1024;
static volatile double sink;

template <class T> struct Make;
template <> struct Make<RG> { static RG of(double h, double l) { return {h, l}; } static void parts(const RG &a, double &h, double &l) { h = a.hi; l = a.lo; } static RG root(const RG &a) { return sqrt(a); } };
template <> struct Make<dd_real> { static dd_real of(double h, double l) { return {h, l}; } static void parts(const dd_real &a, double &h, double &l) { h = a.x[0]; l = a.x[1]; } static dd_real root(const dd_real &a) { return sqrt(a); } };
template <> struct Make<MF> { static MF of(double h, double l) { MF m; m.limbs[0] = h; m.limbs[1] = l; return m; } static void parts(const MF &a, double &h, double &l) { h = a.limbs[0]; l = a.limbs[1]; } static MF root(const MF &a) { return a; } };
template <> struct Make<F128> { static F128 of(double h, double l) { return static_cast<F128>(h) + static_cast<F128>(l); } static void parts(const F128 &a, double &h, double &l) { h = static_cast<double>(a); l = static_cast<double>(static_cast<F128>(a - static_cast<F128>(h))); } static F128 root(const F128 &a) { using std::sqrt; return sqrt(a); } };

struct Add { template <class T> static T run(const T &a, const T &b) { return a + b; } static constexpr const char *name = "add"; };
struct Sub { template <class T> static T run(const T &a, const T &b) { return a - b; } static constexpr const char *name = "sub"; };
struct Mul { template <class T> static T run(const T &a, const T &b) { return a * b; } static constexpr const char *name = "mul"; };
struct Div { template <class T> static T run(const T &a, const T &b) { return a / b; } static constexpr const char *name = "div"; };
struct Sqrt { template <class T> static T run(const T &a, const T &) { return Make<T>::root(a); } static constexpr const char *name = "sqrt"; };

template <class T, class Op> __attribute__((noinline)) void each(const T *a, const T *b, T *c) {
    for (size_t i = 0; i < N; ++i) c[i] = Op::run(a[i], b[i]);
}
template <class T> __attribute__((noinline)) void axpy(const T &s, const T *a, T *c) {
    for (size_t i = 0; i < N; ++i) c[i] = c[i] + s * a[i];
}
template <class T> __attribute__((noinline)) T dot(const T *a, const T *b) {
    T s = Make<T>::of(0.0, 0.0);
    for (size_t i = 0; i < N; ++i) s = s + a[i] * b[i];
    return s;
}
static double hi_[2][N], lo_[2][N];

struct Timer {
    std::vector<double> t[7];
};
template <class T> void round_of(Timer &out) {
    static std::vector<T> a(N), b(N), c(N);
    for (size_t i = 0; i < N; ++i) { a[i] = Make<T>::of(hi_[0][i], lo_[0][i]); b[i] = Make<T>::of(hi_[1][i], lo_[1][i]); c[i] = b[i]; }
    auto time = [&](int k, auto &&f) {
        const auto t0 = Clock::now();
        for (int r = 0; r < 32; ++r) f();
        const std::chrono::duration<double, std::nano> d = Clock::now() - t0;
        out.t[k].push_back(d.count() / (32.0 * N));
    };
    time(0, [&] { each<T, Add>(a.data(), b.data(), c.data()); });
    time(1, [&] { each<T, Mul>(a.data(), b.data(), c.data()); });
    time(2, [&] { each<T, Div>(a.data(), b.data(), c.data()); });
    time(3, [&] { each<T, Sqrt>(a.data(), b.data(), c.data()); });
    const T tiny = Make<T>::of(0x1p-60, 0.0);
    time(4, [&] { axpy<T>(tiny, a.data(), c.data()); });
    double h = 0, l = 0;
    time(5, [&] { Make<T>::parts(dot<T>(a.data(), b.data()), h, l); sink = h; });
}
static double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
static unsigned long long state = 88172645463325252ULL;
static unsigned long long rnd() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; }
static double unit() { return static_cast<double>(rnd() >> 11) * 0x1p-53; }
static void random_dd(double &h, double &l, int spread, bool positive) {
    h = std::ldexp(1.0 + unit(), static_cast<int>(rnd() % static_cast<unsigned>(2 * spread + 1)) - spread);
    if (!positive && (rnd() & 1)) h = -h;
    l = h * 0x1p-53 * (2.0 * unit() - 1.0) * 0.999;
    const double s = h + l; l = l - (s - h); h = s;
}
template <class T, class Op> double worst(int op, long count) {
    mpfr_t x, y, z, r, t;
    mpfr_inits2(400, x, y, z, r, t, static_cast<mpfr_ptr>(nullptr));
    double most = 0.0;
    state = 88172645463325252ULL;
    for (long i = 0; i < count; ++i) {
        double ah, al, bh, bl, h, l;
        random_dd(ah, al, i % 2 ? 1 : 40, op == 4);
        random_dd(bh, bl, i % 2 ? 1 : 40, false);
        Make<T>::parts(Op::run(Make<T>::of(ah, al), Make<T>::of(bh, bl)), h, l);
        mpfr_set_d(x, ah, MPFR_RNDN); mpfr_add_d(x, x, al, MPFR_RNDN);
        mpfr_set_d(y, bh, MPFR_RNDN); mpfr_add_d(y, y, bl, MPFR_RNDN);
        if (op == 0) mpfr_add(z, x, y, MPFR_RNDN);
        if (op == 1) mpfr_sub(z, x, y, MPFR_RNDN);
        if (op == 2) mpfr_mul(z, x, y, MPFR_RNDN);
        if (op == 3) mpfr_div(z, x, y, MPFR_RNDN);
        if (op == 4) mpfr_sqrt(z, x, MPFR_RNDN);
        if (mpfr_zero_p(z)) continue;
        mpfr_set_d(r, h, MPFR_RNDN); mpfr_add_d(r, r, l, MPFR_RNDN);
        mpfr_sub(t, r, z, MPFR_RNDN); mpfr_div(t, t, z, MPFR_RNDN);
        most = std::max(most, std::fabs(mpfr_get_d(t, MPFR_RNDN)));
    }
    mpfr_clears(x, y, z, r, t, static_cast<mpfr_ptr>(nullptr));
    return most * 0x1p106;
}
template <class T> void accuracy(const char *name, bool root) {
    const long count = 2000000;
    std::printf("%-22s add %.3f  sub %.3f  mul %.3f  div %.3f  sqrt %.3f\n", name, worst<T, Add>(0, count),
                worst<T, Sub>(1, count), worst<T, Mul>(2, count), worst<T, Div>(3, count),
                root ? worst<T, Sqrt>(4, count) : 0.0);
}
int main() {
    for (size_t i = 0; i < N; ++i) { random_dd(hi_[0][i], lo_[0][i], 3, true); random_dd(hi_[1][i], lo_[1][i], 3, true); }
    Timer rg, qd, mf, fq;
    for (int r = 0; r < 41; ++r) { round_of<RG>(rg); round_of<dd_real>(qd); round_of<MF>(mf); round_of<F128>(fq); }
    std::printf("%-22s%8s%8s%8s%8s%8s%8s   ns per operation\n", "", "add", "mul", "div", "sqrt", "axpy", "dot");
    auto line = [](const char *n, Timer &t) {
        std::printf("%-22s", n);
        for (int k = 0; k < 6; ++k) std::printf("%8.2f", median(t.t[k]));
        std::printf("\n");
    };
    line("dd64", rg); line("QD dd_real", qd); line("dznl MultiFloat<2>", mf); line(sizeof(F128) == 16 ? "float128 (quadmath)" : "double", fq);
    std::printf("largest relative error in units of 2^-106\n");
    accuracy<RG>("dd64", true);
    accuracy<dd_real>("QD dd_real", true);
    accuracy<MF>("dznl MultiFloat<2>", false);
}

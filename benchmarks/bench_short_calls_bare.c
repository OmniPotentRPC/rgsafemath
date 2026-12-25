#include <math.h>
#include <stddef.h>
double bare_call(const double *x, const double *y, size_t n) { (void)y; (void)n; return x[0]; }
double bare_dot(const double *x, const double *y, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s = fma(x[i], y[i], s);
    return s;
}
double bare_dot2(const double *x, const double *y, size_t n) {
    double s = 0.0, c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double p = x[i] * y[i], e = fma(x[i], y[i], -p);
        const double t = s + p, v = t - s;
        c += ((s - (t - v)) + (p - v)) + e;
        s = t;
    }
    return s + c;
}
double bare_sum2(const double *x, const double *y, size_t n) {
    double s = 0.0, c = 0.0;
    (void)y;
    for (size_t i = 0; i < n; ++i) {
        const double t = s + x[i], v = t - s;
        c += (s - (t - v)) + (x[i] - v);
        s = t;
    }
    return s + c;
}

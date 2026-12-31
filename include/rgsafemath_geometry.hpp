// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Vectors, cells and symmetric eigensystems in three dimensions, for C++17 and
// later. The header needs no library, allocates nothing and has no static
// data, so the same functions run on the host and on a device:
//   CUDA and HIP    the functions are __host__ __device__
//   OpenMP offload  define RGSAFEMATH_OFFLOAD before the include
//
// LowerCell, squared3 and norm3 have the bits of rgsafemath_lanes.hpp: each
// product rounds before it enters a sum. The compiler may fuse the products of
// the other functions.
#ifndef RGSAFEMATH_GEOMETRY_HPP
#define RGSAFEMATH_GEOMETRY_HPP

#include <cmath>

#include "rgsafemath_scalar.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define RGSAFEMATH_ANYWHERE __host__ __device__ static inline
#define RGSAFEMATH_ANYWHERE_MEMBER __host__ __device__ inline
#elif defined(__GNUC__)
// Each source file keeps its own copy, for the instruction set it is built for.
#define RGSAFEMATH_ANYWHERE static inline
#define RGSAFEMATH_ANYWHERE_MEMBER __attribute__((always_inline)) inline
#else
#define RGSAFEMATH_ANYWHERE static inline
#define RGSAFEMATH_ANYWHERE_MEMBER inline
#endif

// A device may run what this pass compiles. CUDA, HIP and SYCL name such a pass. An OpenMP pass for
// a device can have all macros of the host, so with RGSAFEMATH_OFFLOAD every pass counts.
#if defined(RGSAFEMATH_OFFLOAD) || defined(__CUDA_ARCH__) || defined(__NVCOMPILER_CUDA__) || \
    defined(__HIP_DEVICE_COMPILE__) || defined(__SYCL_DEVICE_ONLY__) || defined(__NVPTX__) || \
    defined(__AMDGCN__) || defined(__SPIR__) || defined(__SPIRV__)
#define RGSAFEMATH_GEOMETRY_DEVICE 1
#endif

#if defined(__SSE2__) && !defined(RGSAFEMATH_GEOMETRY_DEVICE) && !defined(__CUDACC__) && \
    !defined(__HIPCC__)
#define RGSAFEMATH_GEOMETRY_PAIR 1
#endif

#if defined(RGSAFEMATH_OFFLOAD)
#pragma omp declare target
#endif

namespace rgsafemath {
namespace geometry {

/// A product as one rounded number, which no later sum fuses with.
RGSAFEMATH_ANYWHERE double rounded(double product) noexcept {
#if defined(RGSAFEMATH_GEOMETRY_DEVICE)
    // Device code takes no register barrier of the host.
    volatile double kept = product;
    return kept;
#elif defined(__CUDACC__) || defined(__HIPCC__)
    // The host pass. A function for both sides calls no function of the host alone.
#if defined(__SSE2__) && !defined(__FMA__) && !defined(__FMA4__) && !defined(__AVX512F__)
    return product;
#elif defined(__SSE2__)
    __asm__("" : "+x"(product));
    return product;
#elif defined(__aarch64__)
    __asm__("" : "+w"(product));
    return product;
#else
    volatile double kept = product;
    return kept;
#endif
#else
    return detail::unfused(product);
#endif
}

/// `x * x` as one rounded number. Where the target has the instruction, a fused step with zero
/// gives the same bits, because a square is never -0. Unlike the barrier it lets loops vectorize.
RGSAFEMATH_ANYWHERE double rounded_square(double x) noexcept {
#if defined(__FMA__) || defined(__AVX512F__) || defined(__aarch64__) || defined(__CUDA_ARCH__) || \
    defined(__HIP_DEVICE_COMPILE__) || defined(__NVPTX__) || defined(__AMDGCN__)
    return std::fma(x, x, 0.0);
#else
    return rounded(x * x);
#endif
}

RGSAFEMATH_ANYWHERE double dot3(const double *a, const double *b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

RGSAFEMATH_ANYWHERE double squared3(double x, double y, double z) noexcept {
    return rounded_square(x) + rounded_square(y) + rounded_square(z);
}

RGSAFEMATH_ANYWHERE double squared2(double x, double y) noexcept { return x * x + y * y; }

/// The dot product of two vectors in a plane.
RGSAFEMATH_ANYWHERE double inner2(double ax, double ay, double bx, double by) noexcept {
    return ax * bx + ay * by;
}

/// The third component of a cross product of two vectors in a plane.
RGSAFEMATH_ANYWHERE double cross2(double ax, double ay, double bx, double by) noexcept {
    return ax * by - ay * bx;
}

/// The square root of the host or the device.
RGSAFEMATH_ANYWHERE double root(double x) noexcept { return std::sqrt(x); }

RGSAFEMATH_ANYWHERE double norm2(double x, double y) noexcept { return std::sqrt(squared2(x, y)); }

RGSAFEMATH_ANYWHERE double norm3(double x, double y, double z) noexcept {
    // With a sign that it knows, GCC leaves out the call that sets errno.
    return std::sqrt(std::fabs(squared3(x, y, z)));
}

/// Three components by value. A pointer to a local array keeps it in memory.
struct Three {
    double x, y, z;
};

/// `a x b` by value.
RGSAFEMATH_ANYWHERE Three cross3(double ax, double ay, double az, double bx, double by,
                                 double bz) noexcept {
    return {ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx};
}

/// `out = a x b`. The output is apart from the inputs.
RGSAFEMATH_ANYWHERE void cross3(const double *a, const double *b, double *out) noexcept {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

/// `a . (b x c)`, the determinant of three rows.
RGSAFEMATH_ANYWHERE double triple3(const double *a, const double *b, const double *c) noexcept {
    double normal[3] = {0.0, 0.0, 0.0};
    cross3(b, c, normal);
    return dot3(a, normal);
}

/// The part of `v` along the unit vector `u`. The output can be `v`.
RGSAFEMATH_ANYWHERE void project3(const double *v, const double *u, double *out) noexcept {
    const double along = dot3(v, u);
    for (int k = 0; k < 3; ++k) out[k] = along * u[k];
}

/// The part of `v` at a right angle to the unit vector `u`. The output can be `v`.
RGSAFEMATH_ANYWHERE void reject3(const double *v, const double *u, double *out) noexcept {
    const double along = dot3(v, u);
    for (int k = 0; k < 3; ++k) out[k] = v[k] - along * u[k];
}

/// The point `p + s u`. The output can be `p`.
RGSAFEMATH_ANYWHERE void move_along3(const double *p, double s, const double *u,
                                     double *out) noexcept {
    for (int k = 0; k < 3; ++k) out[k] = p[k] + s * u[k];
}

/// Add the product of a column `a` and a row `b` to `m`.
RGSAFEMATH_ANYWHERE void add_outer3(double m[3][3], const double *a, const double *b) noexcept {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) m[i][j] += a[i] * b[j];
    }
}

/// `out = m v` for a matrix with rows `m[0]`, `m[1]` and `m[2]`, apart from the inputs.
RGSAFEMATH_ANYWHERE void apply3(const double m[3][3], const double *v, double *out) noexcept {
    for (int k = 0; k < 3; ++k) out[k] = dot3(m[k], v);
}

/// `out = m^T v`, apart from the inputs.
RGSAFEMATH_ANYWHERE void apply_transposed3(const double m[3][3], const double *v,
                                           double *out) noexcept {
    for (int k = 0; k < 3; ++k) out[k] = m[0][k] * v[0] + m[1][k] * v[1] + m[2][k] * v[2];
}

/// The inverse of a matrix from its cofactors. Returns the determinant. When that is zero,
/// each element of the output is infinite or not a number.
RGSAFEMATH_ANYWHERE double invert3(const double m[3][3], double out[3][3]) noexcept {
    double column[3][3];
    cross3(m[1], m[2], column[0]);
    cross3(m[2], m[0], column[1]);
    cross3(m[0], m[1], column[2]);
    const double determinant = dot3(m[0], column[0]);
    const double scale = 1.0 / determinant;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) out[i][j] = scale * column[j][i];
    }
    return determinant;
}

/// A cell whose edge vectors are (lx, 0, 0), (xy, ly, 0) and (xz, yz, lz).
struct LowerCell {
    double lx, ly, lz, xy, xz, yz;

    /// Coordinates of a vector along the edge vectors.
    RGSAFEMATH_ANYWHERE_MEMBER Three fractions(double x, double y, double z) const noexcept {
        const double c = z / lz;
        const double b = (rounded(y) - rounded(yz * c)) / ly;
        return {(rounded(x) - rounded(xy * b) - rounded(xz * c)) / lx, b, c};
    }
    /// `fractions(ax, ay, az)` less `fractions(bx, by, bz)`, with the bits of the two calls. On
    /// the host each division serves both points.
    RGSAFEMATH_ANYWHERE_MEMBER Three fraction_gap(double ax, double ay, double az, double bx, double by,
                                           double bz) const noexcept {
#if defined(RGSAFEMATH_GEOMETRY_PAIR)
        const auto both = [](double v) { return _mm_set1_pd(v); };
        const auto points = [](double p, double q) { return detail::unfused(_mm_set_pd(q, p)); };
        const auto product = [](__m128d p, __m128d q) { return detail::unfused(_mm_mul_pd(p, q)); };
        const auto apart = [](__m128d v) { return _mm_cvtsd_f64(_mm_sub_sd(v, _mm_unpackhi_pd(v, v))); };
        const __m128d c = _mm_div_pd(_mm_set_pd(bz, az), both(lz));
        const __m128d y = _mm_sub_pd(points(ay, by), product(both(yz), c));
        const __m128d b = _mm_div_pd(y, both(ly));
        const __m128d x = _mm_sub_pd(_mm_sub_pd(points(ax, bx), product(both(xy), b)), product(both(xz), c));
        return {apart(_mm_div_pd(x, both(lx))), apart(b), apart(c)};
#else
        const Three a = fractions(ax, ay, az);
        const Three b = fractions(bx, by, bz);
        return {a.x - b.x, a.y - b.y, a.z - b.z};
#endif
    }
    /// The vector with these coordinates along the edge vectors.
    RGSAFEMATH_ANYWHERE_MEMBER Three cartesian(double a, double b, double c) const noexcept {
        return {rounded(lx * a) + rounded(xy * b) + rounded(xz * c),
                rounded(ly * b) + rounded(yz * c), rounded(lz * c)};
    }
    /// `fractions` in place.
    RGSAFEMATH_ANYWHERE_MEMBER void to_fractions(double *v) const noexcept {
        const Three s = fractions(v[0], v[1], v[2]);
        v[0] = s.x;
        v[1] = s.y;
        v[2] = s.z;
    }
    /// `cartesian` in place.
    RGSAFEMATH_ANYWHERE_MEMBER void from_fractions(double *v) const noexcept {
        const Three r = cartesian(v[0], v[1], v[2]);
        v[0] = r.x;
        v[1] = r.y;
        v[2] = r.z;
    }
    /// Take the nearest integers off the fractional difference, in place. The result is the
    /// shortest image when it is below half the smallest width of the cell.
    RGSAFEMATH_ANYWHERE_MEMBER void wrap(double *v) const noexcept {
        to_fractions(v);
        for (int k = 0; k < 3; ++k) v[k] -= std::round(v[k]);
        from_fractions(v);
    }
};

/// Eigenvalues and eigenvectors of a symmetric matrix of order `N` by cyclic Jacobi rotations
/// (Demmel and Veselic, SIAM J. Matrix Anal. Appl. 13, 1204, 1992).
///
/// The matrix is overwritten. Row `k` of `vector` is the unit eigenvector of `value[k]`, in no
/// order. A rotation is left out when it moves both eigenvalues by less than their rounding, so
/// the small eigenvalues of a positive definite matrix keep their digits. No closed form does.
/// Returns the number of sweeps, which stays below ten for the orders in use here. A caller that
/// needs only an estimate passes a smaller `limit`; after one sweep every pair has turned once.
/// An entry that is not finite makes the output not a number.
template <int N>
RGSAFEMATH_ANYWHERE int symmetric_eigen(double (&a)[N][N], double (&value)[N],
                                        double (&vector)[N][N], int limit = 32) noexcept {
    static_assert(N >= 2, "a rotation takes two rows");
    constexpr double unit = 0x1p-53;
    double largest = 0.0;
    double check = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            vector[i][j] = i == j ? 1.0 : 0.0;
            const double size = std::fabs(a[i][j]);
            largest = size > largest ? size : largest;
            check += a[i][j] - a[i][j];
        }
    }
    if (!(check == 0.0)) {
        for (int i = 0; i < N; ++i) {
            value[i] = check;
            for (int j = 0; j < N; ++j) vector[i][j] = check;
        }
        return 0;
    }
    // The squares below stay in range once the largest entry is near one.
    int exponent = 0;
    const bool scale = largest > 0.0 && !(largest > 0x1p-300 && largest < 0x1p300);
    if (scale) {
        std::frexp(largest, &exponent);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) a[i][j] = std::ldexp(a[i][j], -exponent);
        }
    }
    int sweep = 0;
    for (; sweep < limit; ++sweep) {
        bool turned = false;
        for (int p = 0; p < N - 1; ++p) {
            for (int q = p + 1; q < N; ++q) {
                const double off = a[p][q];
                const double app = a[p][p];
                const double aqq = a[q][q];
                if (!(off * off > unit * unit * std::fabs(app) * std::fabs(aqq))) {
                    if (std::fabs(off) <= unit * std::sqrt(std::fabs(app)) * std::sqrt(std::fabs(aqq)))
                        continue;
                }
                turned = true;
                const double gap = aqq - app;
                const double twice = 2.0 * off;
                const double sum = gap * gap + twice * twice;
                const double size = sum > 0x1p-900 ? std::sqrt(sum) : std::hypot(gap, twice);
                const double t = twice / (gap + std::copysign(size, gap));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                a[p][p] = app - t * off;
                a[q][q] = aqq + t * off;
                a[p][q] = a[q][p] = 0.0;
                for (int r = 0; r < N; ++r) {
                    if (r != p && r != q) {
                        const double rp = a[r][p];
                        const double rq = a[r][q];
                        a[r][p] = a[p][r] = c * rp - s * rq;
                        a[r][q] = a[q][r] = s * rp + c * rq;
                    }
                    const double vp = vector[p][r];
                    const double vq = vector[q][r];
                    vector[p][r] = c * vp - s * vq;
                    vector[q][r] = s * vp + c * vq;
                }
            }
        }
        if (!turned) break;
    }
    for (int i = 0; i < N; ++i) value[i] = scale ? std::ldexp(a[i][i], exponent) : a[i][i];
    return sweep;
}

/// Position of the largest of `N` values.
template <int N>
RGSAFEMATH_ANYWHERE int largest_of(const double (&value)[N]) noexcept {
    int best = 0;
    for (int k = 1; k < N; ++k) best = value[k] > value[best] ? k : best;
    return best;
}

/// The matrix whose largest eigenvector is the quaternion (w, x, y, z) of the rotation that
/// brings one frame onto another, from `h[i][j] = sum from_i to_j`
/// (Horn, J. Opt. Soc. Am. A 4, 629, 1987).
RGSAFEMATH_ANYWHERE void horn_matrix(const double h[3][3], double (&k)[4][4]) noexcept {
    k[0][0] = h[0][0] + h[1][1] + h[2][2];
    k[1][1] = h[0][0] - h[1][1] - h[2][2];
    k[2][2] = -h[0][0] + h[1][1] - h[2][2];
    k[3][3] = -h[0][0] - h[1][1] + h[2][2];
    k[0][1] = k[1][0] = h[1][2] - h[2][1];
    k[0][2] = k[2][0] = h[2][0] - h[0][2];
    k[0][3] = k[3][0] = h[0][1] - h[1][0];
    k[1][2] = k[2][1] = h[0][1] + h[1][0];
    k[1][3] = k[3][1] = h[2][0] + h[0][2];
    k[2][3] = k[3][2] = h[1][2] + h[2][1];
}

/// The matrix of a unit quaternion (w, x, y, z), for column vectors.
RGSAFEMATH_ANYWHERE void quaternion_matrix(const double *q, double (&r)[3][3]) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    r[0][0] = 1.0 - 2.0 * (y * y + z * z);
    r[0][1] = 2.0 * (x * y - z * w);
    r[0][2] = 2.0 * (x * z + y * w);
    r[1][0] = 2.0 * (x * y + z * w);
    r[1][1] = 1.0 - 2.0 * (x * x + z * z);
    r[1][2] = 2.0 * (y * z - x * w);
    r[2][0] = 2.0 * (x * z - y * w);
    r[2][1] = 2.0 * (y * z + x * w);
    r[2][2] = 1.0 - 2.0 * (x * x + y * y);
}

/// The unit quaternion (w, x, y, z) of a rotation matrix for column vectors. It is found from the
/// largest of its four components (Shepperd, J. Guid. Control 1, 223, 1978), which is positive.
RGSAFEMATH_ANYWHERE void matrix_quaternion(const double r[3][3], double (&q)[4]) noexcept {
    const double trace = r[0][0] + r[1][1] + r[2][2];
    int best = 0;
    double most = trace;
    for (int k = 0; k < 3; ++k) {
        if (r[k][k] > most) {
            most = r[k][k];
            best = k + 1;
        }
    }
    if (best == 0) {
        q[0] = 1.0 + trace;
        q[1] = r[2][1] - r[1][2];
        q[2] = r[0][2] - r[2][0];
        q[3] = r[1][0] - r[0][1];
    } else {
        const int i = best - 1, j = best % 3, k = (best + 1) % 3;
        q[0] = r[k][j] - r[j][k];
        q[1 + i] = 1.0 + r[i][i] - r[j][j] - r[k][k];
        q[1 + j] = r[j][i] + r[i][j];
        q[1 + k] = r[k][i] + r[i][k];
    }
    const double size = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (double &part : q) part /= size;
}

} // namespace geometry
} // namespace rgsafemath

#if defined(RGSAFEMATH_OFFLOAD)
#pragma omp end declare target
#endif

#endif // RGSAFEMATH_GEOMETRY_HPP

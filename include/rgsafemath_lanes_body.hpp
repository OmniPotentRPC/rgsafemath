// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// One set of lanes for rgsafemath_lanes.hpp, which includes this file once for
// each width. Include that header instead.
#ifndef RGSAFEMATH_LANES_NAME
#error "include rgsafemath_lanes.hpp"
#endif

namespace rgsafemath {
namespace lanes {
namespace RGSAFEMATH_LANES_NAME {

/// Doubles side by side. A product is rounded before it enters a sum, whatever the compiler may
/// fuse, so each lane has the bits of the scalar expression. `mul_add` and `mul_sub` round once at
/// every width. With two lanes or one they call `std::fma`, which is slow without that instruction.
struct Pack {
    static constexpr int width = RGSAFEMATH_LANES_WIDTH;
#if RGSAFEMATH_LANES_WIDTH == 8
    using Value = __m512d;
    using Mask = __mmask8;
#elif RGSAFEMATH_LANES_WIDTH == 4
    using Value = __m256d;
    using Mask = __m256d;
#elif RGSAFEMATH_LANES_WIDTH == 2
    using Value = __m128d;
    using Mask = __m128d;
#else
    using Value = double;
    using Mask = bool;
#endif
    Value v;

    RGSAFEMATH_LANES_MEMBER Pack() noexcept {}
#if RGSAFEMATH_LANES_WIDTH > 1
    RGSAFEMATH_LANES_MEMBER Pack(Value value) noexcept : v(value) {}
#endif

#if RGSAFEMATH_LANES_WIDTH == 8
    RGSAFEMATH_LANES_MEMBER Pack(double x) noexcept : v(_mm512_set1_pd(x)) {}
    RGSAFEMATH_LANES_MEMBER static Pack load(const double *p) noexcept { return _mm512_loadu_pd(p); }
    RGSAFEMATH_LANES_MEMBER void store(double *p) const noexcept { _mm512_storeu_pd(p, v); }
#elif RGSAFEMATH_LANES_WIDTH == 4
    RGSAFEMATH_LANES_MEMBER Pack(double x) noexcept : v(_mm256_set1_pd(x)) {}
    RGSAFEMATH_LANES_MEMBER static Pack load(const double *p) noexcept { return _mm256_loadu_pd(p); }
    RGSAFEMATH_LANES_MEMBER void store(double *p) const noexcept { _mm256_storeu_pd(p, v); }
#elif RGSAFEMATH_LANES_WIDTH == 2
    RGSAFEMATH_LANES_MEMBER Pack(double x) noexcept : v(_mm_set1_pd(x)) {}
    RGSAFEMATH_LANES_MEMBER static Pack load(const double *p) noexcept { return _mm_loadu_pd(p); }
    RGSAFEMATH_LANES_MEMBER void store(double *p) const noexcept { _mm_storeu_pd(p, v); }
#else
    RGSAFEMATH_LANES_MEMBER Pack(double x) noexcept : v(x) {}
    RGSAFEMATH_LANES_MEMBER static Pack load(const double *p) noexcept { return *p; }
    RGSAFEMATH_LANES_MEMBER void store(double *p) const noexcept { *p = v; }
#endif
};

using Mask = Pack::Mask;

#if RGSAFEMATH_LANES_WIDTH == 8
#define RGSAFEMATH_LANES_OP(name) _mm512_##name##_pd
#define RGSAFEMATH_LANES_COMPARE(a, b, how) _mm512_cmp_pd_mask((a).v, (b).v, how)
#elif RGSAFEMATH_LANES_WIDTH == 4
#define RGSAFEMATH_LANES_OP(name) _mm256_##name##_pd
#define RGSAFEMATH_LANES_COMPARE(a, b, how) _mm256_cmp_pd((a).v, (b).v, how)
#elif RGSAFEMATH_LANES_WIDTH == 2
#define RGSAFEMATH_LANES_OP(name) _mm_##name##_pd
#endif

/// Keep a product apart from the sum that follows it.
RGSAFEMATH_LANES_INLINE Pack rounded(Pack a) noexcept {
#if RGSAFEMATH_LANES_WIDTH == 8
    __asm__("" : "+v"(a.v));
#elif RGSAFEMATH_LANES_WIDTH > 1
    __asm__("" : "+x"(a.v));
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)) && \
    defined(__SSE2__)
    __asm__("" : "+x"(a.v));
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    __asm__("" : "+w"(a.v));
#elif defined(__GNUC__) || defined(__clang__)
    volatile double v = a.v;
    a.v = v;
#endif
    return a;
}

#if RGSAFEMATH_LANES_WIDTH > 1
RGSAFEMATH_LANES_INLINE Pack operator+(Pack a, Pack b) noexcept { return RGSAFEMATH_LANES_OP(add)(a.v, b.v); }
RGSAFEMATH_LANES_INLINE Pack operator-(Pack a, Pack b) noexcept { return RGSAFEMATH_LANES_OP(sub)(a.v, b.v); }
RGSAFEMATH_LANES_INLINE Pack operator*(Pack a, Pack b) noexcept {
    return rounded(RGSAFEMATH_LANES_OP(mul)(a.v, b.v));
}
RGSAFEMATH_LANES_INLINE Pack operator/(Pack a, Pack b) noexcept { return RGSAFEMATH_LANES_OP(div)(a.v, b.v); }
RGSAFEMATH_LANES_INLINE Pack sqrt(Pack a) noexcept { return RGSAFEMATH_LANES_OP(sqrt)(a.v); }
/// The smaller lane, or that of `b` when one is not a number.
RGSAFEMATH_LANES_INLINE Pack min(Pack a, Pack b) noexcept { return RGSAFEMATH_LANES_OP(min)(a.v, b.v); }
/// The larger lane, or that of `b` when one is not a number.
RGSAFEMATH_LANES_INLINE Pack max(Pack a, Pack b) noexcept { return RGSAFEMATH_LANES_OP(max)(a.v, b.v); }
#else
RGSAFEMATH_LANES_INLINE Pack operator+(Pack a, Pack b) noexcept { return a.v + b.v; }
RGSAFEMATH_LANES_INLINE Pack operator-(Pack a, Pack b) noexcept { return a.v - b.v; }
RGSAFEMATH_LANES_INLINE Pack operator*(Pack a, Pack b) noexcept { return rounded(a.v * b.v); }
RGSAFEMATH_LANES_INLINE Pack operator/(Pack a, Pack b) noexcept { return a.v / b.v; }
RGSAFEMATH_LANES_INLINE Pack sqrt(Pack a) noexcept { return std::sqrt(a.v); }
RGSAFEMATH_LANES_INLINE Pack min(Pack a, Pack b) noexcept { return a.v < b.v ? a.v : b.v; }
RGSAFEMATH_LANES_INLINE Pack max(Pack a, Pack b) noexcept { return a.v > b.v ? a.v : b.v; }
#endif

/// The operand with its sign bit flipped, zeros included.
RGSAFEMATH_LANES_INLINE Pack operator-(Pack a) noexcept { return Pack(-0.0) - a; }

#if RGSAFEMATH_LANES_WIDTH == 8
RGSAFEMATH_LANES_INLINE Pack mul_add(Pack a, Pack b, Pack c) noexcept { return _mm512_fmadd_pd(a.v, b.v, c.v); }
RGSAFEMATH_LANES_INLINE Pack mul_sub(Pack a, Pack b, Pack c) noexcept { return _mm512_fmsub_pd(a.v, b.v, c.v); }
RGSAFEMATH_LANES_INLINE Pack abs(Pack a) noexcept { return _mm512_andnot_pd(_mm512_set1_pd(-0.0), a.v); }
RGSAFEMATH_LANES_INLINE Pack with_sign(Pack size, Pack sign) noexcept {
    const Pack bit(-0.0);
    return _mm512_or_pd(_mm512_andnot_pd(bit.v, size.v), _mm512_and_pd(bit.v, sign.v));
}
RGSAFEMATH_LANES_INLINE Mask both(Mask a, Mask b) noexcept { return static_cast<Mask>(a & b); }
RGSAFEMATH_LANES_INLINE Mask either(Mask a, Mask b) noexcept { return static_cast<Mask>(a | b); }
RGSAFEMATH_LANES_INLINE unsigned bits(Mask m) noexcept { return m; }
/// `yes` where the mask is set, `no` elsewhere.
RGSAFEMATH_LANES_INLINE Pack select(Mask m, Pack yes, Pack no) noexcept { return _mm512_mask_blend_pd(m, no.v, yes.v); }
#elif RGSAFEMATH_LANES_WIDTH == 4
RGSAFEMATH_LANES_INLINE Pack mul_add(Pack a, Pack b, Pack c) noexcept { return _mm256_fmadd_pd(a.v, b.v, c.v); }
RGSAFEMATH_LANES_INLINE Pack mul_sub(Pack a, Pack b, Pack c) noexcept { return _mm256_fmsub_pd(a.v, b.v, c.v); }
RGSAFEMATH_LANES_INLINE Pack abs(Pack a) noexcept { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a.v); }
RGSAFEMATH_LANES_INLINE Pack with_sign(Pack size, Pack sign) noexcept {
    const Pack bit(-0.0);
    return _mm256_or_pd(_mm256_andnot_pd(bit.v, size.v), _mm256_and_pd(bit.v, sign.v));
}
RGSAFEMATH_LANES_INLINE Mask both(Mask a, Mask b) noexcept { return _mm256_and_pd(a, b); }
RGSAFEMATH_LANES_INLINE Mask either(Mask a, Mask b) noexcept { return _mm256_or_pd(a, b); }
RGSAFEMATH_LANES_INLINE unsigned bits(Mask m) noexcept { return static_cast<unsigned>(_mm256_movemask_pd(m)); }
RGSAFEMATH_LANES_INLINE Pack select(Mask m, Pack yes, Pack no) noexcept { return _mm256_blendv_pd(no.v, yes.v, m); }
#elif RGSAFEMATH_LANES_WIDTH == 2
RGSAFEMATH_LANES_INLINE Pack mul_add(Pack a, Pack b, Pack c) noexcept {
    double x[2], y[2], z[2];
    a.store(x);
    b.store(y);
    c.store(z);
    return _mm_setr_pd(std::fma(x[0], y[0], z[0]), std::fma(x[1], y[1], z[1]));
}
RGSAFEMATH_LANES_INLINE Pack mul_sub(Pack a, Pack b, Pack c) noexcept {
    return mul_add(a, b, _mm_xor_pd(c.v, _mm_set1_pd(-0.0)));
}
RGSAFEMATH_LANES_INLINE Pack abs(Pack a) noexcept { return _mm_andnot_pd(_mm_set1_pd(-0.0), a.v); }
RGSAFEMATH_LANES_INLINE Pack with_sign(Pack size, Pack sign) noexcept {
    const Pack bit(-0.0);
    return _mm_or_pd(_mm_andnot_pd(bit.v, size.v), _mm_and_pd(bit.v, sign.v));
}
RGSAFEMATH_LANES_INLINE Mask both(Mask a, Mask b) noexcept { return _mm_and_pd(a, b); }
RGSAFEMATH_LANES_INLINE Mask either(Mask a, Mask b) noexcept { return _mm_or_pd(a, b); }
RGSAFEMATH_LANES_INLINE unsigned bits(Mask m) noexcept { return static_cast<unsigned>(_mm_movemask_pd(m)); }
RGSAFEMATH_LANES_INLINE Pack select(Mask m, Pack yes, Pack no) noexcept {
    return _mm_or_pd(_mm_and_pd(m, yes.v), _mm_andnot_pd(m, no.v));
}
#else
RGSAFEMATH_LANES_INLINE Pack mul_add(Pack a, Pack b, Pack c) noexcept { return std::fma(a.v, b.v, c.v); }
RGSAFEMATH_LANES_INLINE Pack mul_sub(Pack a, Pack b, Pack c) noexcept { return std::fma(a.v, b.v, -c.v); }
RGSAFEMATH_LANES_INLINE Pack abs(Pack a) noexcept { return std::fabs(a.v); }
RGSAFEMATH_LANES_INLINE Pack with_sign(Pack size, Pack sign) noexcept { return std::copysign(size.v, sign.v); }
RGSAFEMATH_LANES_INLINE Mask both(Mask a, Mask b) noexcept { return a && b; }
RGSAFEMATH_LANES_INLINE Mask either(Mask a, Mask b) noexcept { return a || b; }
RGSAFEMATH_LANES_INLINE unsigned bits(Mask m) noexcept { return m ? 1u : 0u; }
RGSAFEMATH_LANES_INLINE Pack select(Mask m, Pack yes, Pack no) noexcept { return m ? yes : no; }
#endif

// A comparison with a lane that is not a number is false.
#if RGSAFEMATH_LANES_WIDTH >= 4
RGSAFEMATH_LANES_INLINE Mask operator<(Pack a, Pack b) noexcept { return RGSAFEMATH_LANES_COMPARE(a, b, _CMP_LT_OQ); }
RGSAFEMATH_LANES_INLINE Mask operator<=(Pack a, Pack b) noexcept { return RGSAFEMATH_LANES_COMPARE(a, b, _CMP_LE_OQ); }
RGSAFEMATH_LANES_INLINE Mask operator==(Pack a, Pack b) noexcept { return RGSAFEMATH_LANES_COMPARE(a, b, _CMP_EQ_OQ); }
#elif RGSAFEMATH_LANES_WIDTH == 2
RGSAFEMATH_LANES_INLINE Mask operator<(Pack a, Pack b) noexcept { return _mm_cmplt_pd(a.v, b.v); }
RGSAFEMATH_LANES_INLINE Mask operator<=(Pack a, Pack b) noexcept { return _mm_cmple_pd(a.v, b.v); }
RGSAFEMATH_LANES_INLINE Mask operator==(Pack a, Pack b) noexcept { return _mm_cmpeq_pd(a.v, b.v); }
#else
RGSAFEMATH_LANES_INLINE Mask operator<(Pack a, Pack b) noexcept { return a.v < b.v; }
RGSAFEMATH_LANES_INLINE Mask operator<=(Pack a, Pack b) noexcept { return a.v <= b.v; }
RGSAFEMATH_LANES_INLINE Mask operator==(Pack a, Pack b) noexcept { return a.v == b.v; }
#endif
RGSAFEMATH_LANES_INLINE Mask operator>(Pack a, Pack b) noexcept { return b < a; }
RGSAFEMATH_LANES_INLINE Mask operator>=(Pack a, Pack b) noexcept { return b <= a; }

#if RGSAFEMATH_LANES_WIDTH == 8
RGSAFEMATH_LANES_INLINE Pack rint(Pack a) noexcept {
    return _mm512_roundscale_pd(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
RGSAFEMATH_LANES_INLINE Pack floor(Pack a) noexcept {
    return _mm512_roundscale_pd(a.v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}
RGSAFEMATH_LANES_INLINE Pack ceil(Pack a) noexcept {
    return _mm512_roundscale_pd(a.v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
}
#elif RGSAFEMATH_LANES_WIDTH == 4
RGSAFEMATH_LANES_INLINE Pack rint(Pack a) noexcept {
    return _mm256_round_pd(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
RGSAFEMATH_LANES_INLINE Pack floor(Pack a) noexcept { return _mm256_floor_pd(a.v); }
RGSAFEMATH_LANES_INLINE Pack ceil(Pack a) noexcept { return _mm256_ceil_pd(a.v); }
#elif RGSAFEMATH_LANES_WIDTH == 2
// 2^52 has a spacing of one, so adding it rounds a smaller magnitude to an integer.
RGSAFEMATH_LANES_INLINE Pack rint(Pack a) noexcept {
    const Pack large(4503599627370496.0);
    const Pack size = abs(a);
    const Pack near = rounded(rounded(size + large) - large);
    return with_sign(select(size < large, near, size), a);
}
RGSAFEMATH_LANES_INLINE Pack floor(Pack a) noexcept {
    const Pack near = rint(a);
    return near - select(near > a, Pack(1.0), Pack(0.0));
}
RGSAFEMATH_LANES_INLINE Pack ceil(Pack a) noexcept {
    const Pack near = rint(a);
    return with_sign(near + select(near < a, Pack(1.0), Pack(0.0)), a);
}
#else
RGSAFEMATH_LANES_INLINE Pack rint(Pack a) noexcept { return std::nearbyint(a.v); }
RGSAFEMATH_LANES_INLINE Pack floor(Pack a) noexcept { return std::floor(a.v); }
RGSAFEMATH_LANES_INLINE Pack ceil(Pack a) noexcept { return std::ceil(a.v); }
#endif
/// The nearest integer, halves away from zero.
RGSAFEMATH_LANES_INLINE Pack round(Pack a) noexcept {
    const Pack size = abs(a);
    const Pack near = rint(size);
    return with_sign(near + select(size - near == Pack(0.5), Pack(1.0), Pack(0.0)), a);
}

#if RGSAFEMATH_LANES_WIDTH > 1
RGSAFEMATH_LANES_INLINE __m128d halves_min(__m128d a) noexcept { return _mm_min_sd(a, _mm_unpackhi_pd(a, a)); }
RGSAFEMATH_LANES_INLINE __m128d halves_max(__m128d a) noexcept { return _mm_max_sd(a, _mm_unpackhi_pd(a, a)); }
#endif
#if RGSAFEMATH_LANES_WIDTH >= 4
RGSAFEMATH_LANES_INLINE __m128d halves_min(__m256d a) noexcept {
    return halves_min(_mm_min_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)));
}
RGSAFEMATH_LANES_INLINE __m128d halves_max(__m256d a) noexcept {
    return halves_max(_mm_max_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)));
}
#endif
#if RGSAFEMATH_LANES_WIDTH == 8
RGSAFEMATH_LANES_INLINE __m128d halves_min(__m512d a) noexcept {
    return halves_min(_mm256_min_pd(_mm512_castpd512_pd256(a), _mm512_extractf64x4_pd(a, 1)));
}
RGSAFEMATH_LANES_INLINE __m128d halves_max(__m512d a) noexcept {
    return halves_max(_mm256_max_pd(_mm512_castpd512_pd256(a), _mm512_extractf64x4_pd(a, 1)));
}
#endif
/// The smallest and the largest lane, when every lane is a number.
#if RGSAFEMATH_LANES_WIDTH > 1
RGSAFEMATH_LANES_INLINE double reduce_min(Pack a) noexcept { return _mm_cvtsd_f64(halves_min(a.v)); }
RGSAFEMATH_LANES_INLINE double reduce_max(Pack a) noexcept { return _mm_cvtsd_f64(halves_max(a.v)); }
#else
RGSAFEMATH_LANES_INLINE double reduce_min(Pack a) noexcept { return a.v; }
RGSAFEMATH_LANES_INLINE double reduce_max(Pack a) noexcept { return a.v; }
#endif

/// The first `n` lanes from memory and `fill` in the others, or a whole pack when `n` is no less
/// than the width. Nothing past the `n` elements is read.
RGSAFEMATH_LANES_INLINE Pack load_first(const double *from, int n, double fill) noexcept {
    if (n >= Pack::width) return Pack::load(from);
#if RGSAFEMATH_LANES_WIDTH == 8
    return _mm512_mask_loadu_pd(_mm512_set1_pd(fill), static_cast<__mmask8>((1u << n) - 1u), from);
#elif RGSAFEMATH_LANES_WIDTH == 4
    alignas(32) static const std::int64_t flag[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    const __m256i in = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(flag + 4 - n));
    return _mm256_blendv_pd(_mm256_set1_pd(fill), _mm256_maskload_pd(from, in), _mm256_castsi256_pd(in));
#elif RGSAFEMATH_LANES_WIDTH == 2
    return n > 0 ? Pack(_mm_loadl_pd(_mm_set1_pd(fill), from)) : Pack(fill);
#else
    return fill;
#endif
}

/// The first `n` lanes to memory, or a whole pack when `n` is no less than the width.
RGSAFEMATH_LANES_INLINE void store_first(Pack from, double *to, int n) noexcept {
    if (n >= Pack::width) {
        from.store(to);
        return;
    }
#if RGSAFEMATH_LANES_WIDTH == 8
    _mm512_mask_storeu_pd(to, static_cast<__mmask8>((1u << n) - 1u), from.v);
#elif RGSAFEMATH_LANES_WIDTH > 1
    double lane[Pack::width];
    from.store(lane);
    for (int k = 0; k < n; ++k) to[k] = lane[k];
#endif
}

/// Lane j of pack i and lane i of pack j exchanged, over `Pack::width` packs.
RGSAFEMATH_LANES_INLINE void transpose(Pack *m) noexcept {
#if RGSAFEMATH_LANES_WIDTH == 8
    __m512d two[8], four[8];
    for (int k = 0; k < 8; k += 2) {
        two[k] = _mm512_unpacklo_pd(m[k].v, m[k + 1].v);
        two[k + 1] = _mm512_unpackhi_pd(m[k].v, m[k + 1].v);
    }
    for (int k = 0; k < 8; k += 4) {
        for (int odd = 0; odd < 2; ++odd) {
            four[k + odd] = _mm512_shuffle_f64x2(two[k + odd], two[k + 2 + odd], 0x88);
            four[k + 2 + odd] = _mm512_shuffle_f64x2(two[k + odd], two[k + 2 + odd], 0xdd);
        }
    }
    for (int odd = 0; odd < 2; ++odd) {
        m[odd].v = _mm512_shuffle_f64x2(four[odd], four[4 + odd], 0x88);
        m[4 + odd].v = _mm512_shuffle_f64x2(four[odd], four[4 + odd], 0xdd);
        m[2 + odd].v = _mm512_shuffle_f64x2(four[2 + odd], four[6 + odd], 0x88);
        m[6 + odd].v = _mm512_shuffle_f64x2(four[2 + odd], four[6 + odd], 0xdd);
    }
#elif RGSAFEMATH_LANES_WIDTH == 4
    const __m256d a = _mm256_unpacklo_pd(m[0].v, m[1].v), b = _mm256_unpackhi_pd(m[0].v, m[1].v);
    const __m256d c = _mm256_unpacklo_pd(m[2].v, m[3].v), d = _mm256_unpackhi_pd(m[2].v, m[3].v);
    m[0].v = _mm256_permute2f128_pd(a, c, 0x20);
    m[1].v = _mm256_permute2f128_pd(b, d, 0x20);
    m[2].v = _mm256_permute2f128_pd(a, c, 0x31);
    m[3].v = _mm256_permute2f128_pd(b, d, 0x31);
#elif RGSAFEMATH_LANES_WIDTH == 2
    const __m128d low = _mm_unpacklo_pd(m[0].v, m[1].v);
    m[1].v = _mm_unpackhi_pd(m[0].v, m[1].v);
    m[0].v = low;
#else
    (void)m;
#endif
}

/// Columns side by side in a row for each lane: lane k of `column[c]` goes to
/// `to[k * stride + c]`, for the first `rows` lanes and `n` columns.
RGSAFEMATH_LANES_INLINE void store_rows(const Pack *column, int n, int rows, double *to,
                                        std::size_t stride) noexcept {
    for (int c = 0; c < n; c += Pack::width) {
        Pack block[Pack::width];
        for (int k = 0; k < Pack::width; ++k) block[k] = c + k < n ? column[c + k] : Pack(0.0);
        transpose(block);
        for (int k = 0; k < rows && k < Pack::width; ++k)
            store_first(block[k], to + static_cast<std::size_t>(k) * stride + c, n - c);
    }
}

/// The elements of an array at `Pack::width` positions.
RGSAFEMATH_LANES_INLINE Pack gather(const double *from, const int *at) noexcept {
#if RGSAFEMATH_LANES_WIDTH == 8
    return _mm512_i32gather_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(at)), from, 8);
#elif RGSAFEMATH_LANES_WIDTH == 4
    return _mm256_i32gather_pd(from, _mm_loadu_si128(reinterpret_cast<const __m128i *>(at)), 8);
#elif RGSAFEMATH_LANES_WIDTH == 2
    return _mm_loadh_pd(_mm_load_sd(from + at[0]), from + at[1]);
#else
    return from[at[0]];
#endif
}

/// Eight doubles in as many packs as they need. A sum kept in one has the same bits at every width.
struct Eight {
    static constexpr int packs = 8 / Pack::width;
    Pack part[packs];

    RGSAFEMATH_LANES_MEMBER Eight() noexcept {}
    RGSAFEMATH_LANES_MEMBER Eight(double x) noexcept {
        for (Pack &p : part) p = Pack(x);
    }
    RGSAFEMATH_LANES_MEMBER static Eight load(const double *from) noexcept {
        Eight out;
        for (int k = 0; k < packs; ++k) out.part[k] = Pack::load(from + k * Pack::width);
        return out;
    }
    RGSAFEMATH_LANES_MEMBER static Eight at(const double *from, const int *index) noexcept {
        Eight out;
        for (int k = 0; k < packs; ++k) out.part[k] = gather(from, index + k * Pack::width);
        return out;
    }
    RGSAFEMATH_LANES_MEMBER void store(double *to) const noexcept {
        for (int k = 0; k < packs; ++k) part[k].store(to + k * Pack::width);
    }
    /// The sum of element k and k + 4, then of those two apart, then of the last two.
    RGSAFEMATH_LANES_MEMBER double sum() const noexcept {
        double v[8];
        store(v);
        return ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
    }
    /// The sum of neighbours, then of neighbouring pairs, then of the two halves.
    RGSAFEMATH_LANES_MEMBER double pairwise_sum() const noexcept {
        double v[8];
        store(v);
        return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    }
};
RGSAFEMATH_LANES_INLINE Eight operator+(Eight a, const Eight &b) noexcept {
    for (int k = 0; k < Eight::packs; ++k) a.part[k] = a.part[k] + b.part[k];
    return a;
}
RGSAFEMATH_LANES_INLINE Eight operator*(Eight a, const Eight &b) noexcept {
    for (int k = 0; k < Eight::packs; ++k) a.part[k] = a.part[k] * b.part[k];
    return a;
}
RGSAFEMATH_LANES_INLINE Eight operator-(Eight a, const Eight &b) noexcept {
    for (int k = 0; k < Eight::packs; ++k) a.part[k] = a.part[k] - b.part[k];
    return a;
}

/// What rounding took from `product`, the rounded product of `a` and `b`. Without a fused
/// instruction the factors are split in halves, which needs them below 2^996.
RGSAFEMATH_LANES_INLINE Pack product_error(Pack a, Pack b, Pack product) noexcept {
#if RGSAFEMATH_LANES_WIDTH >= 4
    return mul_sub(a, b, product);
#else
    const Pack split(134217729.0); // 2^27 + 1
    const Pack pa = split * a, pb = split * b;
    const Pack ah = pa - (pa - a), bh = pb - (pb - b);
    const Pack al = a - ah, bl = b - bh;
    return ((ah * bh - product) + ah * bl + al * bh) + al * bl;
#endif
}
RGSAFEMATH_LANES_INLINE Eight product_error(const Eight &a, const Eight &b, Eight product) noexcept {
    for (int k = 0; k < Eight::packs; ++k)
        product.part[k] = product_error(a.part[k], b.part[k], product.part[k]);
    return product;
}

/// A sum of two values, `lo` below the last bit of `hi`, for V a Pack or an Eight.
template <class V> struct Twofold {
    V hi, lo;
};
template <class V> RGSAFEMATH_LANES_INLINE Twofold<V> two_sum(const V &a, const V &b) noexcept {
    const V sum = a + b;
    const V back = sum - a;
    return {sum, (a - (sum - back)) + (b - back)};
}
template <class V> RGSAFEMATH_LANES_INLINE Twofold<V> two_product(const V &a, const V &b) noexcept {
    const V product = a * b;
    return {product, product_error(a, b, product)};
}
template <class V>
RGSAFEMATH_LANES_INLINE Twofold<V> operator+(const Twofold<V> &a, const Twofold<V> &b) noexcept {
    const Twofold<V> s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
    const Twofold<V> c = two_sum(s.hi, s.lo + t.hi);
    return two_sum(c.hi, c.lo + t.lo);
}
template <class V> RGSAFEMATH_LANES_INLINE Twofold<V> operator+(const Twofold<V> &a, const V &b) noexcept {
    const Twofold<V> s = two_sum(a.hi, b);
    return two_sum(s.hi, s.lo + a.lo);
}
template <class V>
RGSAFEMATH_LANES_INLINE Twofold<V> operator*(const Twofold<V> &a, const Twofold<V> &b) noexcept {
    const Twofold<V> p = two_product(a.hi, b.hi);
    return two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}
template <class V> RGSAFEMATH_LANES_INLINE Twofold<V> operator*(const Twofold<V> &a, const V &b) noexcept {
    const Twofold<V> p = two_product(a.hi, b);
    return two_sum(p.hi, p.lo + a.lo * b);
}

/// The sum of the eight twofold values, in the order of `Eight::sum`.
RGSAFEMATH_LANES_INLINE void sum(const Twofold<Eight> &a, double &hi, double &lo) noexcept {
    double high[16], low[16];
    Twofold<Eight> total = a;
    for (int step = 4; step > 0; step /= 2) {
        total.hi.store(high);
        total.lo.store(low);
        for (int k = 0; k < step; ++k) {
            high[8 + k] = high[k];
            low[8 + k] = low[k];
        }
        total = total + Twofold<Eight> {Eight::load(high + step), Eight::load(low + step)};
    }
    total.hi.store(high);
    total.lo.store(low);
    hi = high[0];
    lo = low[0];
}

/// The number of set lanes in `bits` of a mask.
RGSAFEMATH_LANES_INLINE int count(unsigned set) noexcept {
#if RGSAFEMATH_LANES_WIDTH >= 4
    return __builtin_popcount(set);
#else
    return static_cast<int>((set & 1u) + (set >> 1)); // two lanes at most
#endif
}

/// Write the lanes of the mask next to each other. The other elements up to the width of the
/// pack hold anything.
RGSAFEMATH_LANES_INLINE void compress(Mask m, Pack a, double *out) noexcept {
#if RGSAFEMATH_LANES_WIDTH == 8
    _mm512_storeu_pd(out, _mm512_maskz_compress_pd(m, a.v));
#elif RGSAFEMATH_LANES_WIDTH == 4
    // Pairs of 32-bit positions, eight to a mask.
    alignas(16) static const std::uint8_t order[16][8] = {
        {0, 1, 0, 1, 0, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 0, 1}, {2, 3, 0, 1, 0, 1, 0, 1}, {0, 1, 2, 3, 0, 1, 0, 1},
        {4, 5, 0, 1, 0, 1, 0, 1}, {0, 1, 4, 5, 0, 1, 0, 1}, {2, 3, 4, 5, 0, 1, 0, 1}, {0, 1, 2, 3, 4, 5, 0, 1},
        {6, 7, 0, 1, 0, 1, 0, 1}, {0, 1, 6, 7, 0, 1, 0, 1}, {2, 3, 6, 7, 0, 1, 0, 1}, {0, 1, 2, 3, 6, 7, 0, 1},
        {4, 5, 6, 7, 0, 1, 0, 1}, {0, 1, 4, 5, 6, 7, 0, 1}, {2, 3, 4, 5, 6, 7, 0, 1}, {0, 1, 2, 3, 4, 5, 6, 7}};
    const __m256i at = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(order[_mm256_movemask_pd(m)])));
    _mm256_storeu_pd(out, _mm256_castps_pd(_mm256_permutevar8x32_ps(_mm256_castpd_ps(a.v), at)));
#elif RGSAFEMATH_LANES_WIDTH == 2
    const Pack moved(_mm_shuffle_pd(a.v, a.v, 1));
    a.store(out);
    if (bits(m) == 2u) moved.store(out);
#else
    (void)m;
    a.store(out);
#endif
}

RGSAFEMATH_LANES_INLINE Pack length2(Pack x, Pack y, Pack z) noexcept { return x * x + y * y + z * z; }

static inline void squares(double px, double py, double pz, const double *x, const double *y,
                           const double *z, std::size_t n, double *square) noexcept {
    const Pack ax(px), ay(py), az(pz);
    std::size_t i = 0;
    for (; i + Pack::width <= n; i += Pack::width) {
        length2(ax - Pack::load(x + i), ay - Pack::load(y + i), az - Pack::load(z + i)).store(square + i);
    }
    if (i == n) return;
    const int left = static_cast<int>(n - i);
    store_first(length2(ax - load_first(x + i, left, px), ay - load_first(y + i, left, py),
                        az - load_first(z + i, left, pz)),
                square + i, left);
}

/// A cell with each value in every lane, for a loop that wraps many differences.
struct WideCell {
    Pack lx, ly, lz, xy, xz, yz, ox, oy, oz;
    bool tilted;
    RGSAFEMATH_LANES_MEMBER explicit WideCell(const Cell &c) noexcept
        : lx(c.lx), ly(c.ly), lz(c.lz), xy(c.tilted ? c.xy : 0.0), xz(c.tilted ? c.xz : 0.0),
          yz(c.tilted ? c.yz : 0.0), ox(c.tilted ? c.ox : 0.0), oy(c.tilted ? c.oy : 0.0),
          oz(c.tilted ? c.oz : 0.0), tilted(c.tilted) {}

    /// Fractional coordinates of a position in a tilted cell.
    RGSAFEMATH_LANES_MEMBER void fractions(Pack &x, Pack &y, Pack &z) const noexcept {
        z = (z - oz) / lz;
        y = (y - oy - yz * z) / ly;
        x = (x - ox - xy * y - xz * z) / lx;
    }
    /// The wrapped difference of two fractional positions of a tilted cell.
    RGSAFEMATH_LANES_MEMBER void wrap_fractions(Pack &x, Pack &y, Pack &z) const noexcept {
        x = x - round(x);
        y = y - round(y);
        z = z - round(z);
        x = lx * x + xy * y + xz * z;
        y = ly * y + yz * z;
        z = lz * z;
    }
    /// The wrapped difference in a straight cell.
    RGSAFEMATH_LANES_MEMBER void wrap_straight(Pack &x, Pack &y, Pack &z) const noexcept {
        const Pack half(0.5);
        x = x - lx * floor(x / lx + half);
        y = y - ly * floor(y / ly + half);
        z = z - lz * floor(z / lz + half);
    }
};

/// One pack of `wrap`. In a tilted cell the point is fractional.
RGSAFEMATH_LANES_INLINE void wrap_step(const WideCell &wide, Pack ax, Pack ay, Pack az, const double *x,
                                       const double *y, const double *z, double *dx, double *dy,
                                       double *dz, double *square) noexcept {
    Pack bx = Pack::load(x), by = Pack::load(y), bz = Pack::load(z);
    if (wide.tilted) {
        wide.fractions(bx, by, bz);
        bx = ax - bx;
        by = ay - by;
        bz = az - bz;
        wide.wrap_fractions(bx, by, bz);
    } else {
        bx = ax - bx;
        by = ay - by;
        bz = az - bz;
        wide.wrap_straight(bx, by, bz);
    }
    bx.store(dx);
    by.store(dy);
    bz.store(dz);
    length2(bx, by, bz).store(square);
}

static inline void wrap(const Cell &cell, double px, double py, double pz, const double *x,
                        const double *y, const double *z, std::size_t n, double *dx, double *dy,
                        double *dz, double *square) noexcept {
    const WideCell wide(cell);
    Pack ax(px), ay(py), az(pz);
    if (wide.tilted) wide.fractions(ax, ay, az);
    std::size_t i = 0;
    for (; i + Pack::width <= n; i += Pack::width)
        wrap_step(wide, ax, ay, az, x + i, y + i, z + i, dx + i, dy + i, dz + i, square + i);
    if (i == n) return;
    double in[3][Pack::width], out[4][Pack::width];
    for (int k = 0; k < Pack::width; ++k) {
        const std::size_t at = std::min(i + static_cast<std::size_t>(k), n - 1);
        in[0][k] = x[at];
        in[1][k] = y[at];
        in[2][k] = z[at];
    }
    wrap_step(wide, ax, ay, az, in[0], in[1], in[2], out[0], out[1], out[2], out[3]);
    for (std::size_t k = i; k < n; ++k) {
        dx[k] = out[0][k - i];
        dy[k] = out[1][k - i];
        dz[k] = out[2][k - i];
        square[k] = out[3][k - i];
    }
}

/// One bit for each lane below `left`.
RGSAFEMATH_LANES_INLINE unsigned live(int left) noexcept {
    const unsigned all = (1u << Pack::width) - 1u;
    return left >= Pack::width ? all : ((1u << left) - 1u);
}
RGSAFEMATH_LANES_INLINE int lowest(unsigned set) noexcept {
#if defined(__GNUC__)
    return __builtin_ctz(set);
#else
    int at = 0;
    while ((set & 1u) == 0u) {
        set >>= 1;
        ++at;
    }
    return at;
#endif
}

/// One bit for each lane whose byte is below `limit`, which can be any `int`. The bytes start at
/// `from`, one to a lane.
RGSAFEMATH_LANES_INLINE unsigned bytes_below(const std::uint8_t *from, int limit) noexcept {
#if RGSAFEMATH_LANES_WIDTH == 8
    const __m256i byte = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(from)));
    return static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(limit), byte))));
#else
    unsigned set = 0;
    for (int k = 0; k < Pack::width; ++k) set |= static_cast<unsigned>(from[k] < limit) << k;
    return set;
#endif
}

/// Write `first` plus the number of each lane in `set` to `to`, from the lowest lane up. Returns
/// how many there are. The other elements up to the width of the pack hold anything.
RGSAFEMATH_LANES_INLINE int store_positions(unsigned set, int first, int *to) noexcept {
#if RGSAFEMATH_LANES_WIDTH == 8
    const __m512i at = _mm512_add_epi32(
        _mm512_set1_epi32(first), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i *>(to),
        _mm512_castsi512_si256(_mm512_maskz_compress_epi32(static_cast<__mmask16>(set), at)));
    return count(set);
#else
    int found = 0;
    for (int k = 0; k < Pack::width; ++k) {
        to[found] = first + k;
        found += static_cast<int>((set >> k) & 1u);
    }
    return found;
#endif
}

/// The lanes of `at`, each a number that fits an `int`, without their fraction.
RGSAFEMATH_LANES_INLINE void store_int(Pack at, int *to) noexcept {
#if RGSAFEMATH_LANES_WIDTH == 8
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(to), _mm512_cvttpd_epi32(at.v));
#elif RGSAFEMATH_LANES_WIDTH == 4
    _mm_storeu_si128(reinterpret_cast<__m128i *>(to), _mm256_cvttpd_epi32(at.v));
#elif RGSAFEMATH_LANES_WIDTH == 2
    _mm_storel_epi64(reinterpret_cast<__m128i *>(to), _mm_cvttpd_epi32(at.v));
#else
    *to = static_cast<int>(at.v);
#endif
}

static inline void line_bins(const double *x, int n, double low, double width, int bins, int *bin) noexcept {
    const Pack start(low), size(width), under(-1.0), over(static_cast<double>(bins));
    for (int i = 0; i < n; i += Pack::width) {
        const Pack at = floor((load_first(x + i, n - i, low) - start) / size);
        // `max` gives its second operand when the first is not a number.
        store_int(min(max(at, under), over), bin + i);
    }
}

static inline void periodic_bins(const double *x, int n, double low, double period, double width,
                                 int bins, int *bin) noexcept {
    const Pack start(low), whole(period), size(width), zero(0.0), last(static_cast<double>(bins - 1));
    for (int i = 0; i < n; i += Pack::width) {
        const Pack from = load_first(x + i, n - i, low) - start;
        const Pack in = from - whole * floor(from / whole);
        // Rounding can leave a value on either end of the period. When neighbouring numbers near
        // the coordinate are farther apart than a period, it can leave one far outside, and an
        // infinite coordinate gives a NaN. `max` takes the NaN to zero.
        const Pack up = select(in < zero, in + whole, in);
        const Pack at = min(max(floor(select(up >= whole, zero, up) / size), zero), last);
        store_int(at, bin + i);
    }
}

static inline Extent extent(const double *x, const double *y, const double *z, int n) noexcept {
    Pack ax = Pack::load(x), ay = Pack::load(y), az = Pack::load(z);
    Pack bx = ax, by = ay, bz = az, far = length2(ax, ay, az);
    for (int i = Pack::width; i < n; i += Pack::width) {
        const Pack px = Pack::load(x + i), py = Pack::load(y + i), pz = Pack::load(z + i);
        ax = min(ax, px);
        bx = max(bx, px);
        ay = min(ay, py);
        by = max(by, py);
        az = min(az, pz);
        bz = max(bz, pz);
        far = max(far, length2(px, py, pz));
    }
    return {{reduce_min(ax), reduce_min(ay), reduce_min(az)},
            {reduce_max(bx), reduce_max(by), reduce_max(bz)},
            reduce_max(far)};
}

static inline double farthest(const double *x, const double *y, const double *z, int n) noexcept {
    // The maximum takes its second value when the first is not a number.
    Pack far(0.0);
    for (int i = 0; i < n; i += Pack::width) {
        far = max(length2(load_first(x + i, n - i, 0.0), load_first(y + i, n - i, 0.0),
                          load_first(z + i, n - i, 0.0)),
                  far);
    }
    return reduce_max(far);
}

static inline void ascending(const double *key, int n, int *at) noexcept {
    // The last keys, filled up with keys that come before none.
    const int full = n - n % Pack::width;
    const Pack last = load_first(key + full, n - full, std::numeric_limits<double>::infinity());
    for (int i = 0; i < n; ++i) {
        const Pack own(key[i]);
        const int home = i - i % Pack::width;
        int before = 0;
        for (int b = 0; b < home; b += Pack::width) before += count(bits(Pack::load(key + b) <= own));
        const Pack here = home < full ? Pack::load(key + home) : last;
        before += count(bits(here < own) | (bits(here == own) & ((1u << (i - home)) - 1u)));
        for (int b = home + Pack::width; b < full; b += Pack::width)
            before += count(bits(Pack::load(key + b) < own));
        if (home < full) before += count(bits(last < own));
        at[before] = i;
    }
}

static inline int within(double px, double py, double pz, const double *x, const double *y,
                         const double *z, int n, double inner2, double outer2,
                         const Kept &kept) noexcept {
    const Pack ax(px), ay(py), az(pz), inner(inner2), outer(outer2);
    int found = 0;
    for (int i = 0; i < n; i += Pack::width) {
        double part[3][Pack::width];
        const double *sx = x + i, *sy = y + i, *sz = z + i;
        if (n - i < Pack::width) {
            for (int k = 0; k < Pack::width; ++k) {
                const int at = std::min(i + k, n - 1);
                part[0][k] = x[at];
                part[1][k] = y[at];
                part[2][k] = z[at];
            }
            sx = part[0];
            sy = part[1];
            sz = part[2];
        }
        const Pack dx = ax - Pack::load(sx), dy = ay - Pack::load(sy), dz = az - Pack::load(sz);
        const Pack square = length2(dx, dy, dz);
        unsigned set = bits(both(square > inner, square <= outer)) & live(n - i);
        if (set == 0) continue;
        double lane[4][Pack::width];
        dx.store(lane[0]);
        dy.store(lane[1]);
        dz.store(lane[2]);
        square.store(lane[3]);
        for (; set != 0; set &= set - 1) {
            if (found >= kept.room) return found;
            const int k = lowest(set);
            kept.index[found] = i + k;
            kept.x[found] = lane[0][k];
            kept.y[found] = lane[1][k];
            kept.z[found] = lane[2][k];
            kept.square[found] = lane[3][k];
            ++found;
        }
    }
    return found;
}

#undef RGSAFEMATH_LANES_OP
#undef RGSAFEMATH_LANES_COMPARE

} // namespace RGSAFEMATH_LANES_NAME
} // namespace lanes
} // namespace rgsafemath

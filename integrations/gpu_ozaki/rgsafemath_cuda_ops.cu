// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Device-resident CUDA kernels for rgsafemath (PyTorch & JAX GPU frontends).
// Zero host transfers. Launches stay on the caller stream: no device
// synchronize and no cudaMemcpy. Multi-block partials are allocated and
// freed in the order of that same stream. Compiled with `--fmad=false`
// to preserve exact IEEE-754 EFT boundaries.
//
// Build:
//   nvcc -O3 -std=c++17 --fmad=false --compiler-options -fPIC -shared \
//     -arch=sm_120 integrations/gpu_ozaki/rgsafemath_cuda_ops.cu \
//     -o librgsafemath_cuda_ops.so

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Exact sums and dot products, rounded once
//
// An accumulator has the value of the sum of digit[i] 2^(53 i - 2148), which holds
// every product of two binary64 numbers without an error. A digit is a signed number
// of 64 bits, so a thousand terms go in before the carries have to be passed on.
// Only the digits of [lo, hi) are in use, four or five of them for most data, and
// only they are cleared, merged and rounded. All of this is integer arithmetic: the
// order of the terms and the number of threads do not change the result.
// ---------------------------------------------------------------------------
static constexpr int kDigitBits = 53;
static constexpr int64_t kDigitMask = (1LL << kDigitBits) - 1;
static constexpr int kDigits = 84;
static constexpr int kLowestExp = -2148;
static constexpr int kTermsPerCarry = 1000;
static constexpr bool kWindowed = true;

static constexpr uint32_t kSawNan = 1u << 0;
static constexpr uint32_t kSawPosInf = 1u << 1;
static constexpr uint32_t kSawNegInf = 1u << 2;
static constexpr uint32_t kSawNegZero = 1u << 3;
static constexpr uint32_t kSawPosZeroOrNonzero = 1u << 4;

struct ExactSum {
    int64_t digit[kDigits];
    int lo;
    int hi;
    uint32_t flags;
};

__device__ __forceinline__ void clear(ExactSum &a) {
    a.lo = kDigits;
    a.hi = 0;
    a.flags = 0u;
}

// Takes the digits [lo, hi) into use, lo < hi.
__device__ __forceinline__ void cover(ExactSum &a, int lo, int hi) {
    if (a.lo >= a.hi) a.lo = a.hi = lo;
    while (a.lo > lo) a.digit[--a.lo] = 0;
    while (a.hi < hi) a.digit[a.hi++] = 0;
}

// Adds W digits of magnitude below 2^53 from digit `at` on. The digit above them
// comes into use for the carries.
template <int W>
__device__ __forceinline__ void add_digits(ExactSum &a, const int64_t (&t)[W], int at) {
    if (at < a.lo || at + W >= a.hi) cover(a, at, at + W + 1);
#pragma unroll
    for (int j = 0; j < W; ++j) a.digit[at + j] += t[j];
}

// Passes the carries on. Every digit but the top one is in [0, 2^53) afterwards.
__device__ __forceinline__ void pass_carries(ExactSum &a) {
    for (int i = a.lo; i + 1 < a.hi; ++i) {
        a.digit[i + 1] += a.digit[i] >> kDigitBits;
        a.digit[i] &= kDigitMask;
    }
}

// W + 1 digits of a sum in registers, the lowest of them at `bit`. A term has W
// digits, so all terms that end in one of the two lowest digits go in here.
template <int W>
struct Window {
    int64_t digit[W + 1];
    int bit;
};
static constexpr int kNoWindow = 1 << 20;

// Moves the digits of the window to those in memory.
template <int W>
__device__ __forceinline__ void flush(ExactSum &a, Window<W> &w) {
    if (w.bit == kNoWindow) return;
    int64_t t[W + 2];
    int64_t carry = 0;
#pragma unroll
    for (int j = 0; j <= W; ++j) {
        carry += w.digit[j];
        t[j] = carry & kDigitMask;
        carry >>= kDigitBits;
        w.digit[j] = 0;
    }
    t[W + 1] = carry;
    add_digits(a, t, w.bit / kDigitBits);
}

__device__ __forceinline__ void add_not_finite(ExactSum &a, double x) {
    a.flags |= isnan(x) ? kSawNan : ((x > 0.0) ? kSawPosInf : kSawNegInf);
}

// Adds x, or x y for a dot product.
template <bool kDot>
__device__ __forceinline__ void add_term(ExactSum &a, Window<kDot ? 3 : 2> &w, double x, double y) {
    // The magnitude is lo + 2^64 hi in units of 2^(bit - 2148).
    const uint32_t xh = static_cast<uint32_t>(__double2hiint(x));
    const uint32_t xl = static_cast<uint32_t>(__double2loint(x));
    const uint32_t ex = (xh >> 20) & 0x7ffu;
    const uint32_t mx = (xh & 0xfffffu) | ((ex != 0u) ? 0x100000u : 0u);
    uint64_t lo;
    uint64_t hi = 0ULL;
    int bit;
    bool negative;
    if constexpr (kDot) {
        const uint32_t yh = static_cast<uint32_t>(__double2hiint(y));
        const uint32_t yl = static_cast<uint32_t>(__double2loint(y));
        const uint32_t ey = (yh >> 20) & 0x7ffu;
        const uint32_t my = (yh & 0xfffffu) | ((ey != 0u) ? 0x100000u : 0u);
        negative = ((xh ^ yh) >> 31) != 0u;
        if (ex == 0x7ffu || ey == 0x7ffu) {
            add_not_finite(a, __dmul_rn(x, y));
            return;
        }
        if ((mx | xl) == 0u || (my | yl) == 0u) {
            a.flags |= negative ? kSawNegZero : kSawPosZeroOrNonzero;
            return;
        }
        const uint64_t p0 = static_cast<uint64_t>(xl) * yl;
        const uint64_t p1 = static_cast<uint64_t>(xl) * my + static_cast<uint64_t>(mx) * yl + (p0 >> 32);
        hi = static_cast<uint64_t>(mx) * my + (p1 >> 32);
        lo = (p1 << 32) | static_cast<uint32_t>(p0);
        bit = static_cast<int>(max(ex, 1u) + max(ey, 1u)) - 2;
    } else {
        negative = (xh >> 31) != 0u;
        if (ex == 0x7ffu) {
            add_not_finite(a, x);
            return;
        }
        if ((mx | xl) == 0u) {
            a.flags |= negative ? kSawNegZero : kSawPosZeroOrNonzero;
            return;
        }
        lo = (static_cast<uint64_t>(mx) << 32) | xl;
        bit = static_cast<int>(max(ex, 1u)) + 1073;
    }
    a.flags |= kSawPosZeroOrNonzero;
    // Two's complement of a negative term.
    if (negative) {
        lo = 0ULL - lo;
        hi = ~hi + ((lo == 0ULL) ? 1ULL : 0ULL);
    }

    // The digits t of the term, shifted up by `shift` bits from digit `at`.
    int at = 0;
    int shift = 0;
    bool second = false;
    if constexpr (kWindowed) {
        shift = bit - w.bit;
        if (static_cast<unsigned int>(shift) >= 2u * kDigitBits) {
            flush(a, w);
            // bit / 53. Going up, the window keeps the digit below that of the term.
            const int digit = (bit * 79138) >> 22;
            w.bit = kDigitBits * ((shift > 0) ? digit - 1 : digit);
            shift = bit - w.bit;
        }
        second = shift >= kDigitBits;
        if (second) shift -= kDigitBits;
    } else {
        at = (bit * 79138) >> 22;
        shift = bit - kDigitBits * at;
    }
    const int down = kDigitBits - shift;
    const int64_t t0 = static_cast<int64_t>(lo << shift) & kDigitMask;
    if constexpr (kDot) {
        const uint64_t v = (lo >> down) | (hi << (64 - down));
        const int64_t t1 = static_cast<int64_t>(v) & kDigitMask;
        const int64_t t2 = static_cast<int64_t>((static_cast<uint64_t>(static_cast<int64_t>(hi) >> down) << 11) | (v >> kDigitBits));
        if constexpr (kWindowed) {
            w.digit[0] += second ? 0 : t0;
            w.digit[1] += second ? t0 : t1;
            w.digit[2] += second ? t1 : t2;
            w.digit[3] += second ? t2 : 0;
        } else {
            add_digits(a, {t0, t1, t2}, at);
        }
    } else {
        const int64_t t1 = static_cast<int64_t>(lo) >> down;
        if constexpr (kWindowed) {
            w.digit[0] += second ? 0 : t0;
            w.digit[1] += second ? t0 : t1;
            w.digit[2] += second ? t1 : 0;
        } else {
            add_digits(a, {t0, t1}, at);
        }
    }
}

// Adds the terms first, first + stride, ... below end. kInFlight of them are read at
// a time, because the bandwidth of the memory needs many loads under way.
template <bool kDot>
__device__ __forceinline__ void add_terms(
    ExactSum &a, const double *x, const double *y, size_t first, size_t end, size_t stride) {
    constexpr int kInFlight = 8;
    Window<kDot ? 3 : 2> w = {{}, kNoWindow};
    int room = kTermsPerCarry;
    for (size_t i = first; i < end; i += kInFlight * stride) {
        double u[kInFlight];
        double v[kInFlight];
#pragma unroll
        for (int j = 0; j < kInFlight; ++j) {
            const size_t k = i + j * stride;
            u[j] = (k < end) ? x[k] : 0.0;
            v[j] = (kDot && k < end) ? y[k] : 0.0;
        }
        if (room < kInFlight) {
            flush(a, w);
            pass_carries(a);
            room = kTermsPerCarry;
        }
        room -= kInFlight;
#pragma unroll
        for (int j = 0; j < kInFlight; ++j) {
            if (i + j * stride < end) add_term<kDot>(a, w, u[j], v[j]);
        }
    }
    flush(a, w);
}

// Leaves the sum over the 32 threads of a warp in each of them.
__device__ __forceinline__ void merge_warp(ExactSum &a) {
    pass_carries(a);
    int lo = a.lo;
    int hi = a.hi;
    uint32_t flags = a.flags;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lo = min(lo, __shfl_xor_sync(~0u, lo, d));
        hi = max(hi, __shfl_xor_sync(~0u, hi, d));
        flags |= __shfl_xor_sync(~0u, flags, d);
    }
    a.flags = flags;
    if (lo >= hi) return;
    cover(a, lo, hi);
    for (int i = lo; i < hi; ++i) {
        long long v = a.digit[i];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(~0u, v, d);
        a.digit[i] = v;
    }
}

// Adds b and leaves the carries where they are.
__device__ __forceinline__ void add_sum(ExactSum &a, const ExactSum &b) {
    a.flags |= b.flags;
    if (b.lo < b.hi) cover(a, b.lo, b.hi);
    for (int i = b.lo; i < b.hi; ++i) a.digit[i] += b.digit[i];
}

// Leaves the sum over a block of kExactBlock threads in thread 0. The threads of a warp
// hold the same sum, and together they copy it to shared memory.
static constexpr int kExactBlock = 256;

__device__ __forceinline__ void merge_block(ExactSum &a) {
    __shared__ ExactSum s_warp[kExactBlock / 32];
    const int lane = threadIdx.x % 32;
    ExactSum &s = s_warp[threadIdx.x / 32];
    for (int i = a.lo + ((lane - a.lo) & 31); i < a.hi; i += 32) s.digit[i] = a.digit[i];
    if (lane == 0) {
        s.lo = a.lo;
        s.hi = a.hi;
        s.flags = a.flags;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kExactBlock / 32; ++w) add_sum(a, s_warp[w]);
        pass_carries(a);
    }
}

// The sum rounded to the nearest binary64, ties to even. Changes the digits.
__device__ double round_exact(ExactSum &a) {
    const uint32_t infinities = a.flags & (kSawPosInf | kSawNegInf);
    if ((a.flags & kSawNan) != 0u || infinities == (kSawPosInf | kSawNegInf)) {
        return __longlong_as_double(0x7ff8000000000000LL);
    }
    if (infinities != 0u) {
        const double inf = __longlong_as_double(0x7ff0000000000000LL);
        return (infinities == kSawPosInf) ? inf : -inf;
    }
    // Digits in [0, 2^53). The carry out of the top one is 0 or -1, the sign.
    int64_t carry = 0;
    for (int i = a.lo; i < a.hi; ++i) {
        carry += a.digit[i];
        a.digit[i] = carry & kDigitMask;
        carry >>= kDigitBits;
    }
    const bool negative = carry < 0;
    if (negative) {
        carry = 1;
        for (int i = a.lo; i < a.hi; ++i) {
            carry += a.digit[i] ^ kDigitMask;
            a.digit[i] = carry & kDigitMask;
            carry >>= kDigitBits;
        }
    }
    int high = a.hi - 1;
    while (high >= a.lo && a.digit[high] == 0) --high;
    if (high < a.lo) return (a.flags == kSawNegZero) ? -0.0 : 0.0;

    const int lead = kDigitBits * high + 63 - __clzll(a.digit[high]);
    const int e = lead + kLowestExp;
    const uint64_t sign = negative ? (1ULL << 63) : 0ULL;
    if (e > 1023) return __longlong_as_double(static_cast<long long>(sign | (0x7ffULL << 52)));

    // Bit `last` counts one unit in the last place of the result.
    const auto digit = [&](int i) -> uint64_t {
        return (i >= a.lo && i < a.hi) ? static_cast<uint64_t>(a.digit[i]) : 0ULL;
    };
    const int last = max(lead - 52, -1074 - kLowestExp);
    const int s = last % kDigitBits;
    uint64_t sig = (digit(last / kDigitBits) >> s) | (digit(last / kDigitBits + 1) << (kDigitBits - s));
    const int below = (last - 1) / kDigitBits;
    const uint64_t half = 1ULL << ((last - 1) % kDigitBits);
    if ((digit(below) & half) != 0ULL) {
        bool up = (sig & 1ULL) != 0ULL || (digit(below) & (half - 1ULL)) != 0ULL;
        for (int i = a.lo; i < below && !up; ++i) up = digit(i) != 0ULL;
        if (up) sig += 1ULL;
    }
    // The leading bit of sig and a carry out of it add to the exponent field.
    const uint64_t field = (e >= -1022) ? static_cast<uint64_t>(e + 1022) : 0ULL;
    return __longlong_as_double(static_cast<long long>(sign | ((field << 52) + sig)));
}

// Sums of rows of `width` terms by one thread each.
template <bool kDot>
__global__ void exact_by_thread_kernel(
    const double *x, const double *y, size_t rows, size_t width, double *out) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    ExactSum a;
    clear(a);
    add_terms<kDot>(a, x, y, row * width, (row + 1) * width, 1);
    out[row] = round_exact(a);
}

// The same by one warp each.
template <bool kDot>
__global__ void exact_by_warp_kernel(
    const double *x, const double *y, size_t rows, size_t width, double *out) {
    const size_t row = static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    ExactSum a;
    clear(a);
    add_terms<kDot>(a, x, y, row * width + lane, (row + 1) * width, 32);
    merge_warp(a);
    if (lane == 0) out[row] = round_exact(a);
}

// The same by one block each. With parts > 1, one block sums one part of a row
// and leaves it in `partial` for exact_from_parts_kernel.
template <bool kDot>
__global__ void exact_by_block_kernel(
    const double *x, const double *y, size_t width, int parts, double *out, ExactSum *partial) {
    const size_t row = blockIdx.x / parts;
    const size_t chunk = (width + parts - 1) / parts;
    const size_t begin = min((blockIdx.x % parts) * chunk, width);
    const size_t end = min(begin + chunk, width);
    ExactSum a;
    clear(a);
    add_terms<kDot>(a, x, y, row * width + begin + threadIdx.x, row * width + end, blockDim.x);
    merge_warp(a);
    merge_block(a);
    if (threadIdx.x != 0) return;
    if (parts == 1) {
        out[row] = round_exact(a);
        return;
    }
    ExactSum &p = partial[blockIdx.x];
    p.lo = a.lo;
    p.hi = a.hi;
    p.flags = a.flags;
    for (int i = a.lo; i < a.hi; ++i) p.digit[i] = a.digit[i];
}

__global__ void exact_from_parts_kernel(const ExactSum *partial, int parts, double *out) {
    const ExactSum *p = partial + static_cast<size_t>(blockIdx.x) * parts;
    ExactSum a;
    clear(a);
    for (int j = threadIdx.x; j < parts; j += blockDim.x) add_sum(a, p[j]);
    merge_warp(a);
    merge_block(a);
    if (threadIdx.x == 0) out[blockIdx.x] = round_exact(a);
}

// ---------------------------------------------------------------------------
// Sum2 and Dot2 of Ogita, Rump and Oishi
//
// These sums are rounded, so their bits depend on the order of the additions. Fewer
// than 16 terms are added in order. More terms go to 256 lanes, term i to lane i mod
// 256, and the lanes are merged in pairs, l with l + 128 first and 0 with 1 last. A
// single sum of more than 1024 terms has up to 256 parts with 256 lanes each, and the
// parts are merged in order. The number of threads that share the lanes does not matter.
// ---------------------------------------------------------------------------
static constexpr int kLanes = 256;

struct Sum2State {
    double s;
    double c;
};

__device__ __forceinline__ Sum2State two_sum_dev(double a, double b) {
    const double s = __dadd_rn(a, b);
    const double bb = __dadd_rn(s, -a);
    const double err = __dadd_rn(__dadd_rn(a, -__dadd_rn(s, -bb)), __dadd_rn(b, -bb));
    return {s, err};
}

__device__ __forceinline__ Sum2State fast_two_sum_dev(double a, double b) {
    const double s = __dadd_rn(a, b);
    const double err = __dadd_rn(b, -__dadd_rn(s, -a));
    return {s, err};
}

__device__ __forceinline__ Sum2State two_prod_dev(double a, double b) {
    const double p = __dmul_rn(a, b);
    const double err = __fma_rn(a, b, -p);
    return {p, err};
}

__device__ __forceinline__ Sum2State sum2_add(Sum2State acc, double x) {
    const Sum2State t = two_sum_dev(acc.s, x);
    return {t.s, __dadd_rn(acc.c, t.c)};
}

// `comp + (q + r)`, matching `Sum2::add_prod` association.
__device__ __forceinline__ Sum2State sum2_add_prod(Sum2State acc, double a, double b) {
    const Sum2State p = two_prod_dev(a, b);
    const Sum2State t = two_sum_dev(acc.s, p.s);
    return {t.s, __dadd_rn(acc.c, __dadd_rn(t.c, p.c))};
}

// `comp + (e + other.comp)`, matching `Sum2::merge`.
__device__ __forceinline__ Sum2State sum2_merge(Sum2State a, Sum2State b) {
    const Sum2State t = two_sum_dev(a.s, b.s);
    return {t.s, __dadd_rn(a.c, __dadd_rn(t.c, b.c))};
}

// Adds term i of a sum, or of a dot product.
template <bool kDot>
__device__ __forceinline__ Sum2State sum2_step(Sum2State acc, const double *x, const double *y, size_t i) {
    if constexpr (kDot) {
        return sum2_add_prod(acc, x[i], y[i]);
    } else {
        return sum2_add(acc, x[i]);
    }
}

// The merged lanes of a run of kLanes terms from `first` on and of the runs every
// `stride` terms after it, up to `end`. kWarps warps share the lanes, and the first
// thread has the result.
template <bool kDot, int kWarps>
__device__ __forceinline__ Sum2State sum2_lanes(
    const double *x, const double *y, size_t first, size_t end, size_t stride) {
    constexpr int kOwn = kLanes / 32 / kWarps;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32 % kWarps;
    Sum2State acc[kOwn] = {};
    for (size_t i = first + 32 * warp + lane; i < end; i += stride) {
#pragma unroll
        for (int j = 0; j < kOwn; ++j) {
            const size_t k = i + 32 * kWarps * j;
            if (k < end) acc[j] = sum2_step<kDot>(acc[j], x, y, k);
        }
    }
    // Pairs in the same thread, in two warps, and in one warp.
#pragma unroll
    for (int off = kOwn / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int j = 0; j < off; ++j) acc[j] = sum2_merge(acc[j], acc[j + off]);
    }
    Sum2State a = acc[0];
    if constexpr (kWarps > 1) {
        __shared__ Sum2State s_buf[kWarps][32];
        for (int off = kWarps / 2; off > 0; off >>= 1) {
            if (warp < 2 * off) s_buf[warp][lane] = a;
            __syncthreads();
            if (warp < off) a = sum2_merge(a, s_buf[warp + off][lane]);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const Sum2State b = {__shfl_down_sync(~0u, a.s, off), __shfl_down_sync(~0u, a.c, off)};
        a = sum2_merge(a, b);
    }
    return a;
}

// Sums of rows of fewer than 16 terms by one thread each.
template <bool kDot>
__global__ void sum2_short_rows_kernel(
    const double *x, const double *y, size_t rows, size_t width, double *out) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    Sum2State acc{0.0, 0.0};
    for (size_t i = row * width; i < (row + 1) * width; ++i) acc = sum2_step<kDot>(acc, x, y, i);
    out[row] = __dadd_rn(acc.s, acc.c);
}

// Sums of longer rows by kWarps warps each.
template <bool kDot, int kWarps>
__global__ void sum2_rows_kernel(
    const double *x, const double *y, size_t rows, size_t width, double *out) {
    const size_t row = static_cast<size_t>(blockIdx.x) * (blockDim.x / 32 / kWarps) + threadIdx.x / 32 / kWarps;
    if (row >= rows) return;
    const Sum2State a = sum2_lanes<kDot, kWarps>(x, y, row * width, (row + 1) * width, kLanes);
    if (threadIdx.x % (32 * kWarps) == 0) out[row] = __dadd_rn(a.s, a.c);
}

// The parts of a single sum by one block each.
template <bool kDot>
__global__ void sum2_parts_kernel(const double *x, const double *y, size_t n, Sum2State *partial) {
    const Sum2State a = sum2_lanes<kDot, kLanes / 32>(
        x, y, static_cast<size_t>(blockIdx.x) * kLanes, n, static_cast<size_t>(gridDim.x) * kLanes);
    if (threadIdx.x == 0) partial[blockIdx.x] = a;
}

__global__ void sum2_from_parts_kernel(const Sum2State *partial, int parts, double *out) {
    Sum2State acc{0.0, 0.0};
    for (int b = 0; b < parts; ++b) acc = sum2_merge(acc, partial[b]);
    out[0] = __dadd_rn(acc.s, acc.c);
}

// ---------------------------------------------------------------------------
// Single-branch Mobius (11,11) erfcx and its derivative
// ---------------------------------------------------------------------------
__constant__ uint64_t kErfcxPHi[12] = {
    0x3ff12f21ddd9f5e2ULL, 0xbfd4d78e7808ec33ULL, 0x3ff01ad78cacad4eULL,
    0xbfd0e2cf836b20f0ULL, 0x3fd792c8102b62eaULL, 0xbfb6284fdd900327ULL,
    0x3fafd2ba61b3b644ULL, 0xbf8927535dffbefdULL, 0x3f71ba2a9b38742aULL,
    0xbf43b7293867811bULL, 0x3f15520e3cec3c8aULL, 0xbed27584c0dd9f43ULL,
};
__constant__ uint64_t kErfcxPLo[12] = {
    0xbc9961e615856590ULL, 0x3c7ab8857804faf4ULL, 0x3c75038f8c79845eULL,
    0x3c7dfad3c9a71b03ULL, 0x3c7bd21ed36e93fdULL, 0x3c574a3c38450620ULL,
    0x3c4249b7e199be6cULL, 0x3c1a9e56fc1c9743ULL, 0xbc18d74cf5aea768ULL,
    0xbbe6025773da0e50ULL, 0xbb4fa54bbdb44062ULL, 0x3b535401a481a6e9ULL,
};
__constant__ uint64_t kErfcxQHi[12] = {
    0x3ff0000000000000ULL, 0x3fe09e27061778f4ULL, 0x3fea12a83ed58f60ULL,
    0x3fdb678d9a2eefdcULL, 0x3fd2514dfd5bc5e3ULL, 0x3fbf4a20c346e6a0ULL,
    0x3fa8bcff9d51fdc8ULL, 0x3f8d59fcb2525157ULL, 0x3f6be0a4b166c76fULL,
    0x3f43095f2196a818ULL, 0x3f11180094a59aa7ULL, 0x3ecdfbc5cb96c8e3ULL,
};
__constant__ uint64_t kErfcxQLo[12] = {
    0x0000000000000000ULL, 0x3c87211c715ea291ULL, 0xbc8a07b66f96f280ULL,
    0xbc7f36e4a1beab4cULL, 0xbc51fb222f7b96adULL, 0xbc5589db33e8f723ULL,
    0xbc3f545f3df47a2aULL, 0xbc06f261cdb90742ULL, 0xbc00eadfd12647aeULL,
    0xbbdc8610c12343deULL, 0x3baac5dba45d3d18ULL, 0xbb0cf2b07b276f5dULL,
};

struct DD {
    double hi;
    double lo;
};

__device__ __forceinline__ double bits_to_f64(uint64_t b) {
    return __longlong_as_double(static_cast<long long>(b));
}

__device__ __forceinline__ DD dd_add_dev(DD a, DD b) {
    const Sum2State t = two_sum_dev(a.hi, b.hi);
    const Sum2State r = fast_two_sum_dev(t.s, __dadd_rn(t.c, __dadd_rn(a.lo, b.lo)));
    return {r.s, r.c};
}

__device__ __forceinline__ DD dd_mul_dev(DD a, DD b) {
    const Sum2State p = two_prod_dev(a.hi, b.hi);
    const double lo = __dadd_rn(p.c, __fma_rn(a.hi, b.lo, __dmul_rn(a.lo, b.hi)));
    const Sum2State r = fast_two_sum_dev(p.s, lo);
    return {r.s, r.c};
}

__device__ __forceinline__ DD dd_div_dev(DD a, DD b) {
    const double q1 = __ddiv_rn(a.hi, b.hi);
    const Sum2State p = two_prod_dev(q1, b.hi);
    const Sum2State r = two_sum_dev(a.hi, -p.s);
    const double rem = __dadd_rn(
        r.s,
        __dadd_rn(__dadd_rn(__dadd_rn(r.c, -p.c), a.lo), -__dmul_rn(q1, b.lo)));
    const double q2 = __ddiv_rn(rem, b.hi);
    const Sum2State res = fast_two_sum_dev(q1, q2);
    return {res.s, res.c};
}

__device__ __forceinline__ DD erfcx_pos_dd_dev(double x) {
    if (x == 0.0) {
        return {1.0, 0.0};
    }
    if (x > 1.0e15) {
        return dd_div_dev(
            {bits_to_f64(0x3fe20dd750429b6dULL), bits_to_f64(0x3c61ae3a914fed80ULL)},
            {x, 0.0});
    }
    const Sum2State num_s = two_sum_dev(x, -3.0);
    const Sum2State den_s = two_sum_dev(x, 3.0);
    const DD num{num_s.s, num_s.c};
    const DD den{den_s.s, den_s.c};
    const DD t = dd_div_dev(num, den);
    const DD t2 = dd_mul_dev(t, t);

    DD pe{bits_to_f64(kErfcxPHi[10]), bits_to_f64(kErfcxPLo[10])};
    DD po{bits_to_f64(kErfcxPHi[11]), bits_to_f64(kErfcxPLo[11])};
    DD qe{bits_to_f64(kErfcxQHi[10]), bits_to_f64(kErfcxQLo[10])};
    DD qo{bits_to_f64(kErfcxQHi[11]), bits_to_f64(kErfcxQLo[11])};

    for (int k = 8; k >= 0; k -= 2) {
        pe = dd_add_dev(dd_mul_dev(pe, t2), {bits_to_f64(kErfcxPHi[k]), bits_to_f64(kErfcxPLo[k])});
        po = dd_add_dev(
            dd_mul_dev(po, t2), {bits_to_f64(kErfcxPHi[k + 1]), bits_to_f64(kErfcxPLo[k + 1])});
        qe = dd_add_dev(dd_mul_dev(qe, t2), {bits_to_f64(kErfcxQHi[k]), bits_to_f64(kErfcxQLo[k])});
        qo = dd_add_dev(
            dd_mul_dev(qo, t2), {bits_to_f64(kErfcxQHi[k + 1]), bits_to_f64(kErfcxQLo[k + 1])});
    }
    const DD pv = dd_add_dev(pe, dd_mul_dev(t, po));
    const DD qv = dd_add_dev(qe, dd_mul_dev(t, qo));
    return dd_div_dev(dd_div_dev(pv, qv), den);
}

// 2^(i / 32) as hi + lo.
__constant__ uint64_t kExp2Hi[32] = {
    0x3ff0000000000000ULL, 0x3ff059b0d3158574ULL, 0x3ff0b5586cf9890fULL,
    0x3ff11301d0125b51ULL, 0x3ff172b83c7d517bULL, 0x3ff1d4873168b9aaULL,
    0x3ff2387a6e756238ULL, 0x3ff29e9df51fdee1ULL, 0x3ff306fe0a31b715ULL,
    0x3ff371a7373aa9cbULL, 0x3ff3dea64c123422ULL, 0x3ff44e086061892dULL,
    0x3ff4bfdad5362a27ULL, 0x3ff5342b569d4f82ULL, 0x3ff5ab07dd485429ULL,
    0x3ff6247eb03a5585ULL, 0x3ff6a09e667f3bcdULL, 0x3ff71f75e8ec5f74ULL,
    0x3ff7a11473eb0187ULL, 0x3ff82589994cce13ULL, 0x3ff8ace5422aa0dbULL,
    0x3ff93737b0cdc5e5ULL, 0x3ff9c49182a3f090ULL, 0x3ffa5503b23e255dULL,
    0x3ffae89f995ad3adULL, 0x3ffb7f76f2fb5e47ULL, 0x3ffc199bdd85529cULL,
    0x3ffcb720dcef9069ULL, 0x3ffd5818dcfba487ULL, 0x3ffdfc97337b9b5fULL,
    0x3ffea4afa2a490daULL, 0x3fff50765b6e4540ULL,
};
__constant__ uint64_t kExp2Lo[32] = {
    0x0000000000000000ULL, 0x3c8d73e2a475b465ULL, 0x3c98a62e4adc610bULL,
    0xbc96c51039449b3aULL, 0xbc819041b9d78a76ULL, 0x3c9e016e00a2643cULL,
    0x3c99b07eb6c70573ULL, 0x3c8612e8afad1255ULL, 0x3c86f46ad23182e4ULL,
    0xbc963aeabf42eae2ULL, 0x3c8ada0911f09ebcULL, 0x3c489b7a04ef80d0ULL,
    0x3c7d4397afec42e2ULL, 0xbc807abe1db13cadULL, 0x3c96324c054647adULL,
    0xbc9383c17e40b497ULL, 0xbc9bdd3413b26456ULL, 0xbc816e4786887a99ULL,
    0xbc841577ee04992fULL, 0xbc9d4c1dd41532d8ULL, 0x3c96e9f156864b27ULL,
    0xbc675fc781b57ebcULL, 0x3c7c7c46b071f2beULL, 0xbc9d2f6edb8d41e1ULL,
    0x3c97a1cd345dcc81ULL, 0xbc75584f7e54ac3bULL, 0x3c811065895048ddULL,
    0x3c7503cbd1e949dbULL, 0x3c82ed02d75b3707ULL, 0xbc91a5cd4f184b5cULL,
    0xbc9e9c23179c2893ULL, 0x3c99d3e12dd8a18bULL,
};
// (exp(r) - 1 - r) / r^2 on the reduced range.
__constant__ uint64_t kExpPoly[5] = {
    0x3fe0000000000000ULL, 0x3fc555555554afd0ULL, 0x3fa55555555534c2ULL,
    0x3f8111156a7aa42dULL, 0x3f56c16f8ee77865ULL,
};

__device__ __forceinline__ double pow2_dev(int m) {
    return __longlong_as_double(static_cast<long long>(m + 1023) << 52);
}

// exp(x) = (hi + lo) * 2^m with the steps of exp_dd_unscaled in elem.rs. The CUDA
// library's exp has other bits.
__device__ __forceinline__ DD exp_dd_unscaled_dev(double x, int *m) {
    const double kf = rint(__dmul_rn(x, bits_to_f64(0x40471547652b82feULL)));
    const int k = static_cast<int>(kf);
    const double r_hi = __dadd_rn(x, -__dmul_rn(kf, bits_to_f64(0x3f962e42ff000000ULL)));
    const Sum2State p = two_prod_dev(kf, bits_to_f64(0xbd7718432a1b0e26ULL));
    const Sum2State r = two_sum_dev(r_hi, -p.s);
    const double dr = __dadd_rn(
        r.c, -__dadd_rn(p.c, __dmul_rn(kf, bits_to_f64(0xba09ff0342542fc3ULL))));

    double q = bits_to_f64(kExpPoly[4]);
    for (int i = 3; i >= 0; --i) {
        q = __fma_rn(q, r.s, bits_to_f64(kExpPoly[i]));
    }
    const double poly = __dadd_rn(dr, __dmul_rn(__dmul_rn(r.s, r.s), q));

    const double th = bits_to_f64(kExp2Hi[k & 31]);
    const double tl = bits_to_f64(kExp2Lo[k & 31]);
    const Sum2State pr = two_prod_dev(th, r.s);
    const Sum2State s = fast_two_sum_dev(th, pr.s);
    const double delta = __dadd_rn(
        __dadd_rn(s.c, pr.c),
        __dadd_rn(__dadd_rn(tl, __dmul_rn(th, poly)), __dmul_rn(tl, r.s)));
    const Sum2State e = fast_two_sum_dev(s.s, delta);
    *m = k >> 5;
    return {e.s, e.c};
}

// erfcx(-ax) = 2 exp(ax^2) - erfcx(ax) for ax > 0, with the steps of erfcx_inline in
// special.rs.
__device__ __forceinline__ double erfcx_neg_dev(double ax) {
    // 2 exp(ax^2) first overflows at this binary64.
    if (ax >= 26.628735713751492) {
        return __longlong_as_double(0x7ff0000000000000LL);
    }
    const Sum2State x2 = two_prod_dev(ax, ax);
    int m = 0;
    const DD e = exp_dd_unscaled_dev(x2.s, &m);
    const double corr = __dadd_rn(x2.c, __dmul_rn(__dmul_rn(0.5, x2.c), x2.c));
    const DD u = dd_mul_dev(e, {1.0, corr});
    if (ax > 6.5) {
        // m + 1 reaches 1024, which takes two factors.
        const int half = (m + 1) / 2;
        return __dmul_rn(
            __dmul_rn(__dadd_rn(u.hi, u.lo), pow2_dev(half)), pow2_dev(m + 1 - half));
    }
    const double scale = pow2_dev(m + 1);
    const DD pos = erfcx_pos_dd_dev(ax);
    const DD r = dd_add_dev(
        {__dmul_rn(u.hi, scale), __dmul_rn(u.lo, scale)}, {-pos.hi, -pos.lo});
    return __dadd_rn(r.hi, r.lo);
}

// Same bits as rgsafemath_erfcx_certified.
__global__ void erfcx_f64_kernel(const double *x, double *out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double xi = x[i];
    if (isnan(xi)) {
        out[i] = xi;
        return;
    }
    if (isinf(xi)) {
        out[i] = (xi > 0.0) ? 0.0 : xi * -1.0;
        return;
    }
    if (xi >= 0.0) {
        const DD r = erfcx_pos_dd_dev(xi);
        out[i] = __dadd_rn(r.hi, r.lo);
        return;
    }
    out[i] = erfcx_neg_dev(-xi);
}

// ERFCX_DERIV_SERIES of special.rs.
__constant__ double kErfcxDerivSeries[16] = {
    1.5,
    3.75,
    13.125,
    59.0625,
    324.84375,
    2111.484375,
    15836.1328125,
    134607.12890625,
    1278767.724609375,
    13427061.1083984375,
    154411202.74658203125,
    1930140034.332275390625,
    26056890463.4857177734375,
    377824911720.54290771484375,
    5856286131668.4150390625,
    96628721172528.84375,
};

// The derivative of erfcx at x for y = erfcx(x), with the steps of erfcx_deriv_inline in
// special.rs.
__device__ __forceinline__ double erfcx_deriv_dev(double x, double y) {
    const double inv_sqrt_pi_hi = bits_to_f64(0x3fe20dd750429b6dULL);
    const double inv_sqrt_pi_lo = bits_to_f64(0x3c61ae3a914fed80ULL);
    if (x >= 10.0) {
        if (x > 1.0e162) {
            return -0.0;
        }
        const double r = __ddiv_rn(1.0, x);
        // b + b_lo = 1 / (sqrt(pi) x^2)
        const double a = __dmul_rn(inv_sqrt_pi_hi, r);
        const double a_lo =
            __dmul_rn(__dadd_rn(__fma_rn(-a, x, inv_sqrt_pi_hi), inv_sqrt_pi_lo), r);
        const double b = __dmul_rn(a, r);
        const double b_lo = __dmul_rn(__dadd_rn(__fma_rn(-b, x, a), a_lo), r);
        // t + t_lo = 1 / x^2
        const double t = __dmul_rn(r, r);
        const double t_lo = __dadd_rn(
            __fma_rn(r, r, -t), __dmul_rn(__dmul_rn(2.0, t), __fma_rn(-r, x, 1.0)));

        double tail = kErfcxDerivSeries[15];
        for (int k = 14; k >= 1; --k) {
            tail = __fma_rn(-t, tail, kErfcxDerivSeries[k]);
        }
        const double q = __fma_rn(-t, tail, kErfcxDerivSeries[0]);
        const double q_lo = __fma_rn(-t, tail, __dadd_rn(kErfcxDerivSeries[0], -q));
        // The sum of the series is 1 - w - w_lo.
        const double w = __dmul_rn(t, q);
        const double w_lo = __dadd_rn(
            __fma_rn(t, q, -w), __dadd_rn(__dmul_rn(t_lo, q), __dmul_rn(t, q_lo)));
        const double cross = __dadd_rn(__dmul_rn(b, w_lo), __dmul_rn(b_lo, w));
        return -__dadd_rn(b, __fma_rn(b, -w, __dadd_rn(b_lo, -cross)));
    }
    const double two_y = __dmul_rn(2.0, y);
    const Sum2State p = two_prod_dev(x, two_y);
    if (isnan(p.s) || isinf(p.s)) {
        return p.s;
    }
    const Sum2State s = two_sum_dev(p.s, __dmul_rn(-2.0, inv_sqrt_pi_hi));
    return __dadd_rn(
        s.s, __dadd_rn(__dadd_rn(s.c, p.c), -__dmul_rn(2.0, inv_sqrt_pi_lo)));
}

// Same bits as rgsafemath_erfcx_deriv_slice.
__global__ void erfcx_deriv_f64_kernel(
    const double *x, const double *y, double *out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = erfcx_deriv_dev(x[i], y[i]);
}

// A pool of scratch memory for the current device. It keeps its memory, less than one
// megabyte for each call under way. The default pool of a device gives memory back
// to the driver at every synchronization, and then an allocation takes longer than
// the sum of a million terms.
static cudaError_t scratch_pool(cudaMemPool_t *pool) {
    static std::mutex mutex;
    static std::vector<cudaMemPool_t> pools;
    int device = 0;
    const cudaError_t device_err = cudaGetDevice(&device);
    if (device_err != cudaSuccess) return device_err;
    const std::lock_guard<std::mutex> lock(mutex);
    if (pools.size() <= static_cast<size_t>(device)) pools.resize(device + 1, nullptr);
    if (pools[device] == nullptr) {
        cudaMemPoolProps props = {};
        props.allocType = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device;
        cudaMemPool_t created = nullptr;
        const cudaError_t create_err = cudaMemPoolCreate(&created, &props);
        if (create_err != cudaSuccess) return create_err;
        cuuint64_t keep = UINT64_MAX;
        const cudaError_t keep_err = cudaMemPoolSetAttribute(created, cudaMemPoolAttrReleaseThreshold, &keep);
        if (keep_err != cudaSuccess) {
            (void)cudaMemPoolDestroy(created);
            return keep_err;
        }
        pools[device] = created;
    }
    *pool = pools[device];
    return cudaSuccess;
}

// Every call has its own partials, in the order of the stream of the caller.
template <typename T>
static cudaError_t alloc_partials(size_t count, cudaStream_t stream, T **out) {
    cudaMemPool_t pool = nullptr;
    const cudaError_t pool_err = scratch_pool(&pool);
    if (pool_err != cudaSuccess) return pool_err;
    void *raw = nullptr;
    const cudaError_t err = cudaMallocFromPoolAsync(&raw, count * sizeof(T), pool, stream);
    *out = static_cast<T *>(raw);
    return err;
}

static int finish_async_scratch(void *ptr, cudaStream_t stream, cudaError_t launch_err) {
    const cudaError_t free_err = cudaFreeAsync(ptr, stream);
    (void)cudaGetLastError();
    if (launch_err != cudaSuccess) {
        return static_cast<int>(launch_err);
    }
    return static_cast<int>(free_err);
}

// Threads that keep the device busy, the fewest terms that are worth a warp when there
// are rows enough for all threads, and the fewest that are worth a block of their own.
static constexpr size_t kFillThreads = size_t(1) << 17;
static constexpr size_t kWarpTerms = 256;
static constexpr size_t kPartTerms = 8192;

// The exact sums, or dot products, of `rows` rows of `width` terms.
template <bool kDot>
static int launch_exact(const double *x, const double *y, size_t rows, size_t width,
                        double *out, void *stream_ptr) {
    if (rows == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    // Threads for each row: enough to fill the device, at most one per term.
    const size_t threads = std::min(width, kFillThreads / rows);
    if (threads < 32 && width < kWarpTerms) {
        exact_by_thread_kernel<kDot><<<(rows + kExactBlock - 1) / kExactBlock, kExactBlock, 0, stream>>>(
            x, y, rows, width, out);
        return static_cast<int>(cudaGetLastError());
    }
    if (threads < kExactBlock) {
        exact_by_warp_kernel<kDot><<<(rows * 32 + kExactBlock - 1) / kExactBlock, kExactBlock, 0, stream>>>(
            x, y, rows, width, out);
        return static_cast<int>(cudaGetLastError());
    }
    const int parts = static_cast<int>(
        std::max<size_t>(std::min(threads / kExactBlock, width / kPartTerms), 1));
    if (parts == 1) {
        exact_by_block_kernel<kDot><<<rows, kExactBlock, 0, stream>>>(x, y, width, 1, out, nullptr);
        return static_cast<int>(cudaGetLastError());
    }
    ExactSum *partial = nullptr;
    const cudaError_t alloc_err = alloc_partials(rows * parts, stream, &partial);
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return static_cast<int>(alloc_err);
    }
    exact_by_block_kernel<kDot><<<rows * parts, kExactBlock, 0, stream>>>(x, y, width, parts, out, partial);
    exact_from_parts_kernel<<<rows, kExactBlock, 0, stream>>>(partial, parts, out);
    return finish_async_scratch(partial, stream, cudaGetLastError());
}

// Rows of which one warp each keeps the device busy.
static constexpr size_t kSum2FillRows = 512;

template <bool kDot>
static int launch_sum2_rows(const double *x, const double *y, size_t rows, size_t width,
                            double *out, void *stream_ptr) {
    if (rows == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (width < 16) {
        sum2_short_rows_kernel<kDot><<<(rows + kLanes - 1) / kLanes, kLanes, 0, stream>>>(x, y, rows, width, out);
    } else if (rows < kSum2FillRows) {
        sum2_rows_kernel<kDot, kLanes / 32><<<rows, kLanes, 0, stream>>>(x, y, rows, width, out);
    } else {
        sum2_rows_kernel<kDot, 1><<<(rows * 32 + kLanes - 1) / kLanes, kLanes, 0, stream>>>(x, y, rows, width, out);
    }
    return static_cast<int>(cudaGetLastError());
}

template <bool kDot>
static int launch_sum2(const double *x, const double *y, size_t n, double *out, void *stream_ptr) {
    // The result depends on the number of parts.
    const int parts = static_cast<int>(std::min<size_t>((n + 1023) / 1024, 256));
    if (parts <= 1) return launch_sum2_rows<kDot>(x, y, 1, n, out, stream_ptr);
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    Sum2State *partial = nullptr;
    const cudaError_t alloc_err = alloc_partials(parts, stream, &partial);
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return static_cast<int>(alloc_err);
    }
    sum2_parts_kernel<kDot><<<parts, kLanes, 0, stream>>>(x, y, n, partial);
    sum2_from_parts_kernel<<<1, 1, 0, stream>>>(partial, parts, out);
    return finish_async_scratch(partial, stream, cudaGetLastError());
}

} // namespace

extern "C" {

int rgsafemath_cuda_repro_sum_f64(
    const double *d_x, size_t n, double *d_out, void *stream_ptr) {
    return launch_exact<false>(d_x, nullptr, 1, n, d_out, stream_ptr);
}

int rgsafemath_cuda_repro_sum_rows_f64(
    const double *d_x, size_t rows, size_t width, double *d_out, void *stream_ptr) {
    return launch_exact<false>(d_x, nullptr, rows, width, d_out, stream_ptr);
}

int rgsafemath_cuda_repro_dot_f64(
    const double *d_x, const double *d_y, size_t n, double *d_out, void *stream_ptr) {
    return launch_exact<true>(d_x, d_y, 1, n, d_out, stream_ptr);
}

int rgsafemath_cuda_repro_dot_rows_f64(
    const double *d_x, const double *d_y, size_t rows, size_t width, double *d_out, void *stream_ptr) {
    return launch_exact<true>(d_x, d_y, rows, width, d_out, stream_ptr);
}

int rgsafemath_cuda_sum2_f64(
    const double *d_x, size_t n, double *d_out, void *stream_ptr) {
    return launch_sum2<false>(d_x, nullptr, n, d_out, stream_ptr);
}

int rgsafemath_cuda_sum2_rows_f64(
    const double *d_x, size_t rows, size_t width, double *d_out, void *stream_ptr) {
    return launch_sum2_rows<false>(d_x, nullptr, rows, width, d_out, stream_ptr);
}

int rgsafemath_cuda_dot2_f64(
    const double *d_x, const double *d_y, size_t n, double *d_out, void *stream_ptr) {
    return launch_sum2<true>(d_x, d_y, n, d_out, stream_ptr);
}

int rgsafemath_cuda_dot2_rows_f64(
    const double *d_x, const double *d_y, size_t rows, size_t width, double *d_out, void *stream_ptr) {
    return launch_sum2_rows<true>(d_x, d_y, rows, width, d_out, stream_ptr);
}

int rgsafemath_cuda_erfcx_f64(
    const double *d_x, double *d_out, size_t n, void *stream_ptr) {
    if (n == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const int blocks = static_cast<int>((n + 255) / 256);
    erfcx_f64_kernel<<<blocks, 256, 0, stream>>>(d_x, d_out, n);
    return static_cast<int>(cudaGetLastError());
}

int rgsafemath_cuda_erfcx_deriv_f64(
    const double *d_x, const double *d_y, double *d_out, size_t n, void *stream_ptr) {
    if (n == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const int blocks = static_cast<int>((n + 255) / 256);
    erfcx_deriv_f64_kernel<<<blocks, 256, 0, stream>>>(d_x, d_y, d_out, n);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

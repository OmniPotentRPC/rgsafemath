// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Device-resident CUDA kernels for rgsafemath (PyTorch & JAX GPU frontends).
// Zero host transfers. Launches stay on the caller stream: no device
// synchronize and no cudaMemcpy. Multi-block partials use cudaMallocAsync
// and cudaFreeAsync on that same stream. Compiled with `--fmad=false`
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

namespace {

// Threads per block of sum2 and dot2. Their results depend on it.
static constexpr int kReproBlock = 256;

// ---------------------------------------------------------------------------
// Exact sums and dot products, rounded once
//
// An accumulator has the value of the sum of limb[i] 2^(32 i - 2148), which holds
// every product of two binary64 numbers without an error. A limb has 64 bits, so
// an addition passes no carry on. Only the limbs of [lo, hi) are in use, five or
// six of them for most data, and only they are cleared, merged and rounded.
// All of this is integer arithmetic: the order of the terms and the number of
// threads do not change the result.
// ---------------------------------------------------------------------------
static constexpr int kLimbs = 132;
static constexpr int kLimbExp = -2148;

static constexpr uint32_t kSawNan = 1u << 0;
static constexpr uint32_t kSawPosInf = 1u << 1;
static constexpr uint32_t kSawNegInf = 1u << 2;
static constexpr uint32_t kSawNegZero = 1u << 3;
static constexpr uint32_t kSawPosZeroOrNonzero = 1u << 4;

struct ExactSum {
    int64_t limb[kLimbs];
    int lo;
    int hi;
    uint32_t flags;
};

__device__ __forceinline__ void clear(ExactSum &a) {
    a.lo = kLimbs;
    a.hi = 0;
    a.flags = 0u;
}

// Takes the limbs [lo, hi) into use, lo < hi.
__device__ __forceinline__ void cover(ExactSum &a, int lo, int hi) {
    if (a.lo >= a.hi) a.lo = a.hi = lo;
    while (a.lo > lo) a.limb[--a.lo] = 0;
    while (a.hi < hi) a.limb[a.hi++] = 0;
}

// Adds w 2^(bit - 2148) or its negative. w has W words, of which the last is 0.
template <int W>
__device__ __forceinline__ void add_words(
    ExactSum &a, const uint32_t (&w)[W], uint32_t bit, bool negative) {
    const int at = static_cast<int>(bit >> 5);
    if (at < a.lo || at + W > a.hi) cover(a, at, at + W);
    // -v = ~v + 1 in two's complement. Its words below the last one count as
    // unsigned numbers, the last one as a signed number.
    const uint32_t flip = negative ? ~0u : 0u;
    uint32_t below = 0u;
#pragma unroll
    for (int j = 0; j < W; ++j) {
        const uint32_t v = __funnelshift_l(below, w[j], bit) ^ flip;
        below = w[j];
        const int64_t part = (j + 1 < W) ? static_cast<int64_t>(static_cast<uint64_t>(v))
                                         : static_cast<int64_t>(static_cast<int32_t>(v));
        a.limb[at + j] += (j == 0) ? part + static_cast<int64_t>(flip & 1u) : part;
    }
}

__device__ __forceinline__ void add_not_finite(ExactSum &a, double x) {
    a.flags |= isnan(x) ? kSawNan : ((x > 0.0) ? kSawPosInf : kSawNegInf);
}

// Adds x, or x y for a dot product.
template <bool kDot>
__device__ __forceinline__ void add_term(ExactSum &a, double x, double y) {
    const uint32_t xh = static_cast<uint32_t>(__double2hiint(x));
    const uint32_t xl = static_cast<uint32_t>(__double2loint(x));
    const uint32_t ex = (xh >> 20) & 0x7ffu;
    const uint32_t mx = (xh & 0xfffffu) | ((ex != 0u) ? 0x100000u : 0u);
    if constexpr (kDot) {
        const uint32_t yh = static_cast<uint32_t>(__double2hiint(y));
        const uint32_t yl = static_cast<uint32_t>(__double2loint(y));
        const uint32_t ey = (yh >> 20) & 0x7ffu;
        const uint32_t my = (yh & 0xfffffu) | ((ey != 0u) ? 0x100000u : 0u);
        const bool negative = ((xh ^ yh) >> 31) != 0u;
        if (ex == 0x7ffu || ey == 0x7ffu) {
            add_not_finite(a, __dmul_rn(x, y));
            return;
        }
        if ((mx | xl) == 0u || (my | yl) == 0u) {
            a.flags |= negative ? kSawNegZero : kSawPosZeroOrNonzero;
            return;
        }
        a.flags |= kSawPosZeroOrNonzero;
        const uint64_t p0 = static_cast<uint64_t>(xl) * yl;
        const uint64_t p1 = static_cast<uint64_t>(xl) * my + static_cast<uint64_t>(mx) * yl + (p0 >> 32);
        const uint64_t p2 = static_cast<uint64_t>(mx) * my + (p1 >> 32);
        const uint32_t w[5] = {static_cast<uint32_t>(p0), static_cast<uint32_t>(p1),
                               static_cast<uint32_t>(p2), static_cast<uint32_t>(p2 >> 32), 0u};
        // The last bits of x and y count 2^(max(ex, 1) - 1075) and 2^(max(ey, 1) - 1075).
        add_words(a, w, max(ex, 1u) + max(ey, 1u) - 2u, negative);
    } else {
        const bool negative = (xh >> 31) != 0u;
        if (ex == 0x7ffu) {
            add_not_finite(a, x);
            return;
        }
        if ((mx | xl) == 0u) {
            a.flags |= negative ? kSawNegZero : kSawPosZeroOrNonzero;
            return;
        }
        a.flags |= kSawPosZeroOrNonzero;
        const uint32_t w[3] = {xl, mx, 0u};
        add_words(a, w, max(ex, 1u) + 1073u, negative);
    }
}

// Adds the terms first, first + stride, ... below end. kInFlight of them are read at
// a time, because the bandwidth of the memory needs many loads under way.
template <bool kDot>
__device__ __forceinline__ void add_terms(
    ExactSum &a, const double *x, const double *y, size_t first, size_t end, size_t stride) {
    constexpr int kInFlight = 8;
    for (size_t i = first; i < end; i += kInFlight * stride) {
        double u[kInFlight];
        double v[kInFlight];
#pragma unroll
        for (int j = 0; j < kInFlight; ++j) {
            const size_t k = i + j * stride;
            u[j] = (k < end) ? x[k] : 0.0;
            v[j] = (kDot && k < end) ? y[k] : 0.0;
        }
#pragma unroll
        for (int j = 0; j < kInFlight; ++j) {
            if (i + j * stride < end) add_term<kDot>(a, u[j], v[j]);
        }
    }
}

// Passes the carries on. Every limb but the top one is in [0, 2^32) afterwards, so
// the sums of 2^30 accumulators still fit.
__device__ __forceinline__ void pass_carries(ExactSum &a) {
    for (int i = a.lo; i + 1 < a.hi; ++i) {
        a.limb[i + 1] += a.limb[i] >> 32;
        a.limb[i] &= 0xffffffffLL;
    }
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
        long long v = a.limb[i];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(~0u, v, d);
        a.limb[i] = v;
    }
}

// Leaves the sum over a block of kExactBlock threads in thread 0. The threads of a
// warp hold the same sum, so each limb of it comes from one of them.
static constexpr int kExactBlock = 256;
static_assert(kExactBlock >= kLimbs, "one thread clears one limb");

__device__ __forceinline__ void merge_block(ExactSum &a) {
    __shared__ unsigned long long s_limb[kLimbs];
    __shared__ int s_lo;
    __shared__ int s_hi;
    __shared__ uint32_t s_flags;
    const int tid = threadIdx.x;
    if (tid < kLimbs) s_limb[tid] = 0ULL;
    if (tid == 0) {
        s_lo = kLimbs;
        s_hi = 0;
        s_flags = 0u;
    }
    __syncthreads();
    for (int i = (a.lo & ~31) + (tid & 31); i < a.hi; i += 32) {
        if (i >= a.lo) atomicAdd(&s_limb[i], static_cast<unsigned long long>(a.limb[i]));
    }
    if ((tid & 31) == 0) {
        atomicMin(&s_lo, a.lo);
        atomicMax(&s_hi, a.hi);
        atomicOr(&s_flags, a.flags);
    }
    __syncthreads();
    if (tid == 0) {
        a.lo = s_lo;
        a.hi = s_hi;
        a.flags = s_flags;
        for (int i = a.lo; i < a.hi; ++i) a.limb[i] = static_cast<int64_t>(s_limb[i]);
    }
}

// The sum rounded to the nearest binary64, ties to even. Changes the limbs.
__device__ double round_exact(ExactSum &a) {
    const uint32_t infinities = a.flags & (kSawPosInf | kSawNegInf);
    if ((a.flags & kSawNan) != 0u || infinities == (kSawPosInf | kSawNegInf)) {
        return __longlong_as_double(0x7ff8000000000000LL);
    }
    if (infinities != 0u) {
        const double inf = __longlong_as_double(0x7ff0000000000000LL);
        return (infinities == kSawPosInf) ? inf : -inf;
    }
    // Sign and magnitude. top is the part above the limbs, in units of limb[hi].
    int64_t top = 0;
    for (int i = a.lo; i < a.hi; ++i) {
        const int64_t v = a.limb[i] + top;
        a.limb[i] = v & 0xffffffffLL;
        top = v >> 32;
    }
    const bool negative = top < 0;
    if (negative) {
        int64_t c = 1;
        for (int i = a.lo; i < a.hi; ++i) {
            c += a.limb[i] ^ 0xffffffffLL;
            a.limb[i] = c & 0xffffffffLL;
            c >>= 32;
        }
        top = ~top + c;
    }
    const auto word = [&](int i) -> uint64_t {
        if (i < a.lo || i > a.hi + 1) return 0ULL;
        if (i < a.hi) return static_cast<uint64_t>(a.limb[i]);
        return (i == a.hi) ? (static_cast<uint64_t>(top) & 0xffffffffULL) : (static_cast<uint64_t>(top) >> 32);
    };
    int high = a.hi + 1;
    while (high >= a.lo && word(high) == 0ULL) --high;
    if (high < a.lo) return (a.flags == kSawNegZero) ? -0.0 : 0.0;

    const int lead = 32 * high + 31 - __clz(static_cast<int>(word(high)));
    const int e = lead + kLimbExp;
    const uint64_t sign = negative ? (1ULL << 63) : 0ULL;
    if (e > 1023) return __longlong_as_double(static_cast<long long>(sign | (0x7ffULL << 52)));

    // Bit `last` counts one unit in the last place of the result.
    const int last = max(lead - 52, -1074 - kLimbExp);
    const int k = last >> 5;
    const int s = last & 31;
    uint64_t sig = (word(k) >> s) | (word(k + 1) << (32 - s));
    if (s > 0) sig |= word(k + 2) << (64 - s);
    const int half = last - 1;
    const uint64_t half_word = word(half >> 5);
    if (((half_word >> (half & 31)) & 1ULL) != 0ULL) {
        bool up = (sig & 1ULL) != 0ULL || (half_word & ((1ULL << (half & 31)) - 1ULL)) != 0ULL;
        for (int i = a.lo; i < (half >> 5) && !up; ++i) up = word(i) != 0ULL;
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
    for (int i = a.lo; i < a.hi; ++i) p.limb[i] = a.limb[i];
}

__global__ void exact_from_parts_kernel(const ExactSum *partial, int parts, double *out) {
    const ExactSum *p = partial + static_cast<size_t>(blockIdx.x) * parts;
    ExactSum a;
    clear(a);
    for (int j = threadIdx.x; j < parts; j += blockDim.x) {
        const int lo = p[j].lo;
        const int hi = p[j].hi;
        a.flags |= p[j].flags;
        if (lo < hi) cover(a, lo, hi);
        for (int i = lo; i < hi; ++i) a.limb[i] += p[j].limb[i];
    }
    merge_warp(a);
    merge_block(a);
    if (threadIdx.x == 0) out[blockIdx.x] = round_exact(a);
}

// ---------------------------------------------------------------------------
// 106-bit Ogita-Rump-Oishi Sum2 & Dot2 (non-contracted IEEE-754)
// ---------------------------------------------------------------------------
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

// The exact sum for one thread, rounded once, or `sum` if that is NaN.
__device__ __noinline__ double exact_sum_or(double sum, const double *x, size_t n) {
    int64_t bins[REPRO_LIMBS];
    uint32_t flags = 0u;
    int pending = 0;
    repro_clear_bins(bins, &flags, &pending);
    for (size_t i = 0; i < n; ++i) {
        repro_add_local(bins, &flags, &pending, x[i]);
    }
    repro_normalize_bins(bins);
    const double exact = repro_finalize_bins(bins, flags);
    return exact != exact ? sum : exact;
}

__device__ __noinline__ double exact_dot_or(
    double sum, const double *x, const double *y, size_t n) {
    ThreadDot acc;
    thread_dot_clear(acc);
    for (size_t i = 0; i < n; ++i) {
        repro_add_prod(acc, x[i], y[i]);
    }
    const double exact = finalize_repro_dot(acc.bins, acc.flags, acc.has_ext, acc.ext);
    return exact != exact ? sum : exact;
}

// Writes `sum + comp`. Every thread of the block calls this with the same `acc`. Where a term or a
// running sum overflowed, the block takes the exact sum instead, rounded once. If that is NaN,
// `acc.s` is NaN as well.
__device__ void block_finish_sum(Sum2State acc, const double *x, size_t n, double *out) {
    const double value = __dadd_rn(acc.s, acc.c);
    if (f64_nonfinite(value)) {
        block_repro_sum(x, n, out);
        if (threadIdx.x == 0 && out[0] != out[0]) {
            out[0] = acc.s;
        }
    } else if (threadIdx.x == 0) {
        out[0] = value;
    }
    __syncthreads();
}

// Writes `sum + comp`. Every thread of the block calls this with the same `acc`. Where a term or a
// running sum overflowed, the block takes the exact sum instead, rounded once. If that is NaN,
// `acc.s` is NaN as well.
__device__ void block_finish_dot(Sum2State acc, const double *x, const double *y, size_t n, double *out) {
    const double value = __dadd_rn(acc.s, acc.c);
    if (f64_nonfinite(value)) {
        block_repro_dot(x, y, n, out);
        if (threadIdx.x == 0 && out[0] != out[0]) {
            out[0] = acc.s;
        }
    } else if (threadIdx.x == 0) {
        out[0] = value;
    }
    __syncthreads();
}

__global__ void sum2_stage1_kernel(const double *x, size_t n, Sum2State *partials) {
    __shared__ Sum2State s_buf[kReproBlock];
    Sum2State acc{0.0, 0.0};
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        acc = sum2_add(acc, x[i]);
    }
    s_buf[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_buf[threadIdx.x] = sum2_merge(s_buf[threadIdx.x], s_buf[threadIdx.x + off]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = s_buf[0];
    }
}

__global__ void dot2_stage1_kernel(
    const double *x, const double *y, size_t n, Sum2State *partials) {
    __shared__ Sum2State s_buf[kReproBlock];
    Sum2State acc{0.0, 0.0};
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        acc = sum2_add_prod(acc, x[i], y[i]);
    }
    s_buf[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_buf[threadIdx.x] = sum2_merge(s_buf[threadIdx.x], s_buf[threadIdx.x + off]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = s_buf[0];
    }
}

__global__ void sum2_stage2_kernel(
    const Sum2State *partials, int n_blocks, const double *x, size_t n, double *out) {
    __shared__ Sum2State total;
    if (threadIdx.x == 0) {
        Sum2State acc{0.0, 0.0};
        for (int b = 0; b < n_blocks; ++b) {
            acc = sum2_merge(acc, partials[b]);
        }
        total = acc;
    }
    __syncthreads();
    block_finish_sum(total, x, n, out);
}

__global__ void dot2_stage2_kernel(
    const Sum2State *partials, int n_blocks, const double *x, const double *y, size_t n, double *out) {
    __shared__ Sum2State total;
    if (threadIdx.x == 0) {
        Sum2State acc{0.0, 0.0};
        for (int b = 0; b < n_blocks; ++b) {
            acc = sum2_merge(acc, partials[b]);
        }
        total = acc;
    }
    __syncthreads();
    block_finish_dot(total, x, y, n, out);
}

__device__ void sum2_sequential(const double *x, size_t n, double *out) {
    Sum2State acc{0.0, 0.0};
    for (size_t i = 0; i < n; ++i) {
        acc = sum2_add(acc, x[i]);
    }
    const double value = __dadd_rn(acc.s, acc.c);
    out[0] = f64_nonfinite(value) ? exact_sum_or(acc.s, x, n) : value;
}

__device__ void dot2_sequential(const double *x, const double *y, size_t n, double *out) {
    Sum2State acc{0.0, 0.0};
    for (size_t i = 0; i < n; ++i) {
        acc = sum2_add_prod(acc, x[i], y[i]);
    }
    const double value = __dadd_rn(acc.s, acc.c);
    out[0] = f64_nonfinite(value) ? exact_dot_or(acc.s, x, y, n) : value;
}

__global__ void sum2_seq_kernel(const double *x, size_t n, double *out) {
    if (threadIdx.x == 0) {
        sum2_sequential(x, n, out);
    }
}

__global__ void dot2_seq_kernel(const double *x, const double *y, size_t n, double *out) {
    if (threadIdx.x == 0) {
        dot2_sequential(x, y, n, out);
    }
}

__device__ void block_sum2(const double *x, size_t n, double *out) {
    __shared__ Sum2State s_buf[kReproBlock];
    if (n < 16) {
        if (threadIdx.x == 0) {
            sum2_sequential(x, n, out);
        }
        __syncthreads();
        return;
    }
    Sum2State acc{0.0, 0.0};
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n; i += static_cast<size_t>(blockDim.x)) {
        acc = sum2_add(acc, x[i]);
    }
    s_buf[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_buf[threadIdx.x] = sum2_merge(s_buf[threadIdx.x], s_buf[threadIdx.x + off]);
        }
        __syncthreads();
    }
    block_finish_sum(s_buf[0], x, n, out);
}

__device__ void block_dot2(const double *x, const double *y, size_t n, double *out) {
    __shared__ Sum2State s_buf[kReproBlock];
    if (n < 16) {
        if (threadIdx.x == 0) {
            dot2_sequential(x, y, n, out);
        }
        __syncthreads();
        return;
    }
    Sum2State acc{0.0, 0.0};
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n; i += static_cast<size_t>(blockDim.x)) {
        acc = sum2_add_prod(acc, x[i], y[i]);
    }
    s_buf[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            s_buf[threadIdx.x] = sum2_merge(s_buf[threadIdx.x], s_buf[threadIdx.x + off]);
        }
        __syncthreads();
    }
    block_finish_dot(s_buf[0], x, y, n, out);
}

__global__ void sum2_rows_kernel(const double *x, size_t rows, size_t width, double *out) {
    for (size_t row = static_cast<size_t>(blockIdx.x); row < rows; row += static_cast<size_t>(gridDim.x)) {
        block_sum2(x + row * width, width, out + row);
    }
}

__global__ void dot2_rows_kernel(
    const double *x, const double *y, size_t rows, size_t width, double *out) {
    for (size_t row = static_cast<size_t>(blockIdx.x); row < rows; row += static_cast<size_t>(gridDim.x)) {
        block_dot2(x + row * width, y + row * width, width, out + row);
    }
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

// Stream-ordered partials. Each multi-block call owns its buffer on the
// caller stream: no process-global scratch, no cudaMalloc/cudaFree device
// sync, and no cross-stream alias. Partials stay on device (no host copy).
template <typename T>
static cudaError_t alloc_partials(size_t count, cudaStream_t stream, T **out) {
    void *raw = nullptr;
    const cudaError_t err = cudaMallocAsync(&raw, count * sizeof(T), stream);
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

// Threads that keep the device busy, and the fewest terms that are worth a block.
static constexpr size_t kFillThreads = size_t(1) << 16;
static constexpr size_t kPartTerms = 8192;

static int blocks_for(size_t n) {
    if (n == 0) {
        return 1;
    }
    const size_t chunk = static_cast<size_t>(kReproBlock) * 4u;
    size_t b = (n + chunk - 1) / chunk;
    if (b < 1) {
        b = 1;
    }
    if (b > 256) {
        b = 256;
    }
    return static_cast<int>(b);
}

static int row_grid(size_t rows) {
    return static_cast<int>(rows < 65535u ? rows : 65535u);
}

// The exact sums, or dot products, of `rows` rows of `width` terms.
template <bool kDot>
static int launch_exact(const double *x, const double *y, size_t rows, size_t width,
                        double *out, void *stream_ptr) {
    if (rows == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    // Threads for each row: enough to fill the device, at most one per term.
    const size_t threads = std::min(width, kFillThreads / rows);
    if (threads < 32) {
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
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (n < 16) {
        sum2_seq_kernel<<<1, 1, 0, stream>>>(d_x, n, d_out);
        return static_cast<int>(cudaGetLastError());
    }
    const int blocks = blocks_for(n);
    Sum2State *partials = nullptr;
    const cudaError_t alloc_err = alloc_partials(blocks, stream, &partials);
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return static_cast<int>(alloc_err);
    }
    sum2_stage1_kernel<<<blocks, kReproBlock, 0, stream>>>(d_x, n, partials);
    sum2_stage2_kernel<<<1, kReproBlock, 0, stream>>>(partials, blocks, d_x, n, d_out);
    return finish_async_scratch(partials, stream, cudaGetLastError());
}

int rgsafemath_cuda_sum2_rows_f64(
    const double *d_x, size_t rows, size_t width, double *d_out, void *stream_ptr) {
    if (rows == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    sum2_rows_kernel<<<row_grid(rows), kReproBlock, 0, stream>>>(d_x, rows, width, d_out);
    return static_cast<int>(cudaGetLastError());
}

int rgsafemath_cuda_dot2_f64(
    const double *d_x, const double *d_y, size_t n, double *d_out, void *stream_ptr) {
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (n < 16) {
        dot2_seq_kernel<<<1, 1, 0, stream>>>(d_x, d_y, n, d_out);
        return static_cast<int>(cudaGetLastError());
    }
    const int blocks = blocks_for(n);
    Sum2State *partials = nullptr;
    const cudaError_t alloc_err = alloc_partials(blocks, stream, &partials);
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return static_cast<int>(alloc_err);
    }
    dot2_stage1_kernel<<<blocks, kReproBlock, 0, stream>>>(d_x, d_y, n, partials);
    dot2_stage2_kernel<<<1, kReproBlock, 0, stream>>>(partials, blocks, d_x, d_y, n, d_out);
    return finish_async_scratch(partials, stream, cudaGetLastError());
}

int rgsafemath_cuda_dot2_rows_f64(
    const double *d_x, const double *d_y, size_t rows, size_t width, double *d_out, void *stream_ptr) {
    if (rows == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    dot2_rows_kernel<<<row_grid(rows), kReproBlock, 0, stream>>>(d_x, d_y, rows, width, d_out);
    return static_cast<int>(cudaGetLastError());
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

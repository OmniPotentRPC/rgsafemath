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

// Kernel Tuner overrides the CTA size at compile time. The shared reduction
// buffer is this size; it must be a power of two in [32, 1024].
#ifndef RGS_CUDA_REPRO_BLOCK_SIZE
#define RGS_CUDA_REPRO_BLOCK_SIZE 256
#endif

namespace {

static constexpr int kReproBlock = RGS_CUDA_REPRO_BLOCK_SIZE;
static_assert(kReproBlock >= 32 && kReproBlock <= 1024, "RGS_CUDA_REPRO_BLOCK_SIZE out of range");
static_assert((kReproBlock & (kReproBlock - 1)) == 0, "RGS_CUDA_REPRO_BLOCK_SIZE must be a power of two");

static constexpr int REPRO_LIMBS = 67;
static constexpr int MIN_EXP = -1074;
static constexpr int FULL_LIMBS = 67;
static constexpr int FULL_BASE = -2148;
// Flush carries well before an i64 limb can overflow. 4096 * 2^32 < 2^45.
static constexpr int NORMALIZE_INTERVAL = 4096;
static constexpr uint64_t CANONICAL_NAN_BITS = 0x7ff8000000000000ULL;

static constexpr uint32_t FLAG_HAS_NAN = 1u << 0;
static constexpr uint32_t FLAG_HAS_POS_INF = 1u << 1;
static constexpr uint32_t FLAG_HAS_NEG_INF = 1u << 2;
static constexpr uint32_t FLAG_HAS_POS_ZERO_OR_NONZERO = 1u << 3;
static constexpr uint32_t FLAG_HAS_NEG_ZERO = 1u << 4;

struct GpuReproPartial {
    int64_t bins[REPRO_LIMBS];
    uint32_t flags;
    uint32_t pad;
};

__device__ __forceinline__ void atomic_add_i64(int64_t *addr, int64_t val) {
    atomicAdd(reinterpret_cast<unsigned long long *>(addr),
              static_cast<unsigned long long>(val));
}

__device__ __forceinline__ void repro_normalize_bins(int64_t *bins) {
    int64_t carry = 0;
    for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
        const int64_t v = bins[i] + carry;
        carry = v >> 32;
        bins[i] = v & 0xffffffffLL;
    }
    bins[REPRO_LIMBS - 1] += carry;
}

// Thread-private exact add. Carries are flushed every NORMALIZE_INTERVAL
// finite nonzero values so a limb cannot approach the i64 limit.
__device__ __forceinline__ void repro_add_local(
    int64_t *bins, uint32_t *flags, int *pending, double x) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    const uint32_t exp_bits = static_cast<uint32_t>((bits >> 52) & 0x7ffULL);
    const uint64_t frac = bits & ((1ULL << 52) - 1ULL);
    const bool neg = (bits >> 63) != 0ULL;

    if (exp_bits == 0x7ffu) {
        if (frac != 0ULL) {
            *flags |= FLAG_HAS_NAN;
        } else if (neg) {
            *flags |= FLAG_HAS_NEG_INF;
        } else {
            *flags |= FLAG_HAS_POS_INF;
        }
        return;
    }

    if (exp_bits == 0u && frac == 0ULL) {
        *flags |= neg ? FLAG_HAS_NEG_ZERO : FLAG_HAS_POS_ZERO_OR_NONZERO;
        return;
    }

    *flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;

    uint64_t mant = 0ULL;
    uint32_t bit_pos = 0u;
    if (exp_bits == 0u) {
        mant = frac;
        bit_pos = 0u;
    } else {
        mant = (1ULL << 52) | frac;
        bit_pos = exp_bits - 1u;
    }

    const uint32_t limb = bit_pos >> 5;
    const uint32_t shift = bit_pos & 31u;
    const uint64_t lo = (mant << shift) & 0xffffffffULL;
    const uint64_t upper = mant >> (32u - shift);
    const uint64_t mid = upper & 0xffffffffULL;
    const uint64_t hi = upper >> 32;

    const int64_t s = neg ? -1LL : 1LL;
    if (lo != 0ULL) {
        bins[limb] += s * static_cast<int64_t>(lo);
    }
    if (mid != 0ULL) {
        bins[limb + 1u] += s * static_cast<int64_t>(mid);
    }
    if (hi != 0ULL) {
        bins[limb + 2u] += s * static_cast<int64_t>(hi);
    }

    *pending += 1;
    if (*pending >= NORMALIZE_INTERVAL) {
        repro_normalize_bins(bins);
        *pending = 0;
    }
}

__device__ __forceinline__ void repro_clear_bins(int64_t *bins, uint32_t *flags, int *pending) {
    for (int i = 0; i < REPRO_LIMBS; ++i) {
        bins[i] = 0;
    }
    *flags = 0u;
    *pending = 0;
}

__device__ __forceinline__ void repro_merge_local_to_shared(
    int64_t *bins, uint32_t flags, int64_t *s_bins, uint32_t *s_flags) {
    repro_normalize_bins(bins);
    for (int i = 0; i < REPRO_LIMBS; ++i) {
        if (bins[i] != 0) {
            atomic_add_i64(&s_bins[i], bins[i]);
        }
    }
    if (flags != 0u) {
        atomicOr(s_flags, flags);
    }
}

__device__ __forceinline__ double repro_finalize_bins(
    int64_t *bins, uint32_t flags) {
    if ((flags & FLAG_HAS_NAN) != 0u) {
        return __longlong_as_double(static_cast<long long>(CANONICAL_NAN_BITS));
    }
    const bool has_pos_inf = (flags & FLAG_HAS_POS_INF) != 0u;
    const bool has_neg_inf = (flags & FLAG_HAS_NEG_INF) != 0u;
    if (has_pos_inf && has_neg_inf) {
        return __longlong_as_double(static_cast<long long>(CANONICAL_NAN_BITS));
    }
    if (has_pos_inf) {
        return __longlong_as_double(0x7ff0000000000000LL);
    }
    if (has_neg_inf) {
        return __longlong_as_double(static_cast<long long>(0xfff0000000000000ULL));
    }

    int64_t carry = 0;
    for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
        const int64_t v = bins[i] + carry;
        carry = v >> 32;
        bins[i] = v & 0xffffffffLL;
    }
    bins[REPRO_LIMBS - 1] += carry;

    const bool negative = bins[REPRO_LIMBS - 1] < 0;
    uint32_t mag[REPRO_LIMBS];
    uint64_t top_extra = 0ULL;

    if (!negative) {
        for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
            mag[i] = static_cast<uint32_t>(bins[i]);
        }
        const uint64_t top = static_cast<uint64_t>(bins[REPRO_LIMBS - 1]);
        mag[REPRO_LIMBS - 1] = static_cast<uint32_t>(top & 0xffffffffULL);
        top_extra = top >> 32;
    } else {
        int64_t borrow = 0;
        for (int i = 0; i < REPRO_LIMBS - 1; ++i) {
            const int64_t v = -bins[i] - borrow;
            if (v < 0) {
                mag[i] = static_cast<uint32_t>(v + (1LL << 32));
                borrow = 1;
            } else {
                mag[i] = static_cast<uint32_t>(v);
                borrow = 0;
            }
        }
        const uint64_t top = static_cast<uint64_t>(-bins[REPRO_LIMBS - 1] - borrow);
        mag[REPRO_LIMBS - 1] = static_cast<uint32_t>(top & 0xffffffffULL);
        top_extra = top >> 32;
    }

    if (top_extra > 0ULL) {
        return __longlong_as_double(static_cast<long long>(
            negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
    }

    int hi_idx = -1;
    for (int i = REPRO_LIMBS - 1; i >= 0; --i) {
        if (mag[i] != 0u) {
            hi_idx = i;
            break;
        }
    }
    if (hi_idx < 0) {
        const bool only_neg_zero =
            ((flags & FLAG_HAS_NEG_ZERO) != 0u) &&
            ((flags & FLAG_HAS_POS_ZERO_OR_NONZERO) == 0u);
        return only_neg_zero ? -0.0 : 0.0;
    }

    const int bit_in_limb = 31 - __clz(static_cast<int>(mag[hi_idx]));
    const int msb_bit = hi_idx * 32 + bit_in_limb;
    const int e_msb = msb_bit + MIN_EXP;
    if (e_msb > 1023) {
        return __longlong_as_double(static_cast<long long>(
            negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
    }

    const uint64_t sign_bit = negative ? (1ULL << 63) : 0ULL;
    if (e_msb < -1022) {
        const uint64_t lo_w = static_cast<uint64_t>(mag[0]);
        const uint64_t hi_w = static_cast<uint64_t>(mag[1]) & ((1ULL << 20) - 1ULL);
        return __longlong_as_double(static_cast<long long>(sign_bit | lo_w | (hi_w << 32)));
    }

    const int lsb_bit = msb_bit - 52;
    const int l0 = lsb_bit >> 5;
    const uint32_t s = static_cast<uint32_t>(lsb_bit & 31);
    const uint64_t w0 = static_cast<uint64_t>(mag[l0]);
    const uint64_t w1 = (l0 + 1 < REPRO_LIMBS) ? static_cast<uint64_t>(mag[l0 + 1]) : 0ULL;
    const uint64_t w2 = (s > 11u && l0 + 2 < REPRO_LIMBS) ? static_cast<uint64_t>(mag[l0 + 2]) : 0ULL;
    uint64_t sig = ((w0 >> s) | (w1 << (32u - s)) | (s > 11u ? (w2 << (64u - s)) : 0ULL)) &
                   ((1ULL << 53) - 1ULL);

    if (lsb_bit > 0) {
        const int gbit = lsb_bit - 1;
        const int gl = gbit >> 5;
        const uint32_t gb = static_cast<uint32_t>(gbit & 31);
        const uint64_t guard = (static_cast<uint64_t>(mag[gl]) >> gb) & 1ULL;
        bool sticky = (gb > 0u) && ((mag[gl] & ((1u << gb) - 1u)) != 0u);
        if (!sticky) {
            for (int k = 0; k < gl; ++k) {
                if (mag[k] != 0u) {
                    sticky = true;
                    break;
                }
            }
        }
        if (guard == 1ULL && (sticky || ((sig & 1ULL) == 1ULL))) {
            sig += 1ULL;
        }
    }

    uint64_t biased_exp = static_cast<uint64_t>(e_msb + 1023);
    if (sig == (1ULL << 53)) {
        sig >>= 1;
        biased_exp += 1ULL;
        if (biased_exp >= 0x7ffULL) {
            return __longlong_as_double(static_cast<long long>(
                negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
        }
    }

    const uint64_t frac = sig & ((1ULL << 52) - 1ULL);
    return __longlong_as_double(static_cast<long long>(sign_bit | (biased_exp << 52) | frac));
}

__device__ void block_repro_sum(const double *x, size_t n, double *out) {
    __shared__ int64_t s_bins[REPRO_LIMBS];
    __shared__ uint32_t s_flags;

    int64_t bins[REPRO_LIMBS];
    uint32_t flags = 0u;
    int pending = 0;
    repro_clear_bins(bins, &flags, &pending);
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n; i += static_cast<size_t>(blockDim.x)) {
        repro_add_local(bins, &flags, &pending, x[i]);
    }

    for (int i = threadIdx.x; i < REPRO_LIMBS; i += blockDim.x) {
        s_bins[i] = 0;
    }
    if (threadIdx.x == 0) {
        s_flags = 0u;
    }
    __syncthreads();
    repro_merge_local_to_shared(bins, flags, s_bins, &s_flags);
    __syncthreads();
    if (threadIdx.x == 0) {
        repro_normalize_bins(s_bins);
        out[0] = (n == 0) ? 0.0 : repro_finalize_bins(s_bins, s_flags);
    }
    __syncthreads();
}

__global__ void repro_sum_single_block_kernel(const double *x, size_t n, double *out) {
    block_repro_sum(x, n, out);
}

__global__ void repro_sum_stage1_kernel(
    const double *x, size_t n, GpuReproPartial *partials) {
    __shared__ int64_t s_bins[REPRO_LIMBS];
    __shared__ uint32_t s_flags;

    int64_t bins[REPRO_LIMBS];
    uint32_t flags = 0u;
    int pending = 0;
    repro_clear_bins(bins, &flags, &pending);

    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        repro_add_local(bins, &flags, &pending, x[i]);
    }

    for (int i = threadIdx.x; i < REPRO_LIMBS; i += blockDim.x) {
        s_bins[i] = 0;
    }
    if (threadIdx.x == 0) {
        s_flags = 0u;
    }
    __syncthreads();
    repro_merge_local_to_shared(bins, flags, s_bins, &s_flags);
    __syncthreads();
    if (threadIdx.x == 0) {
        repro_normalize_bins(s_bins);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < REPRO_LIMBS; i += blockDim.x) {
        partials[blockIdx.x].bins[i] = s_bins[i];
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x].flags = s_flags;
    }
}

__global__ void repro_sum_stage2_kernel(
    const GpuReproPartial *partials, int n_blocks, double *out) {
    __shared__ int64_t s_bins[REPRO_LIMBS];
    __shared__ uint32_t s_flags;

    for (int limb = threadIdx.x; limb < REPRO_LIMBS; limb += blockDim.x) {
        int64_t acc = 0;
        for (int b = 0; b < n_blocks; ++b) {
            acc += partials[b].bins[limb];
        }
        s_bins[limb] = acc;
    }
    if (threadIdx.x == 0) {
        uint32_t f = 0u;
        for (int b = 0; b < n_blocks; ++b) {
            f |= partials[b].flags;
        }
        s_flags = f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        repro_normalize_bins(s_bins);
        out[0] = repro_finalize_bins(s_bins, s_flags);
    }
}

__global__ void repro_sum_rows_kernel(
    const double *x, size_t rows, size_t width, double *out) {
    for (size_t row = static_cast<size_t>(blockIdx.x); row < rows; row += static_cast<size_t>(gridDim.x)) {
        block_repro_sum(x + row * width, width, out + row);
    }
}

// ---------------------------------------------------------------------------
// Exact repro_dot: fast two_prod into ReproAcc, extreme products on a
// base-2^-2148 67-limb lattice (same split as CPU repro_dot).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void add_shifted_full(uint64_t *acc, __int128 term, int shift) {
    if (shift < 0) {
        return;
    }
    const int start = shift / 64;
    const int r = shift - start * 64;
    const uint64_t lo = static_cast<uint64_t>(term);
    const uint64_t hi = static_cast<uint64_t>(term >> 64);
    const uint64_t sign = term < 0 ? ~0ULL : 0ULL;
    bool carry = false;
    for (int j = 0; start + j < FULL_LIMBS; ++j) {
        uint64_t word = 0ULL;
        if (r == 0) {
            word = (j == 0) ? lo : ((j == 1) ? hi : sign);
        } else if (j == 0) {
            word = lo << r;
        } else if (j == 1) {
            word = (hi << r) | (lo >> (64 - r));
        } else if (j == 2) {
            word = (sign << r) | (hi >> (64 - r));
        } else {
            word = sign;
        }
        if (j >= (r == 0 ? 2 : 3) && carry == (sign != 0ULL)) {
            break;
        }
        uint64_t *dst = &acc[start + j];
        const uint64_t s1 = *dst + word;
        const bool c1 = s1 < *dst;
        const uint64_t s2 = s1 + (carry ? 1ULL : 0ULL);
        const bool c2 = s2 < s1;
        *dst = s2;
        carry = c1 || c2;
    }
}

__device__ __forceinline__ uint64_t ext_word(const uint64_t *limbs, int i) {
    return (i < 0 || i >= FULL_LIMBS) ? 0ULL : limbs[i];
}

__device__ double round_dyadic_full(const uint64_t *limbs, int exp2, bool neg) {
    const uint64_t sign = neg ? (1ULL << 63) : 0ULL;
    int top = -1;
    for (int i = FULL_LIMBS - 1; i >= 0; --i) {
        if (limbs[i] != 0ULL) {
            top = i;
            break;
        }
    }
    if (top < 0) {
        return __longlong_as_double(static_cast<long long>(sign));
    }
    const int lz = __clzll(limbs[top]);
    const int bl = 64 * top + 64 - lz;
    const int e = exp2 + bl - 1;
    if (e > 1023) {
        return __longlong_as_double(static_cast<long long>(sign | (0x7ffULL << 52)));
    }
    const int lsb = (e >= -1022) ? (bl - 53) : (-1074 - exp2);
    uint64_t m = 0ULL;
    if (lsb <= 0) {
        const int sh = -lsb;
        m = (sh >= 64) ? 0ULL : (ext_word(limbs, 0) << static_cast<uint32_t>(sh));
    } else {
        const int r = lsb % 64;
        const int w = lsb / 64;
        uint64_t q = ext_word(limbs, w) >> r;
        if (r != 0) {
            q |= ext_word(limbs, w + 1) << (64 - r);
        }
        const int half = lsb - 1;
        const int h = half / 64;
        const int hr = half - h * 64;
        const uint64_t hw = ext_word(limbs, h);
        if (((hw >> hr) & 1ULL) != 0ULL) {
            bool sticky = (hr > 0) && ((hw & ((1ULL << hr) - 1ULL)) != 0ULL);
            if (!sticky) {
                const int lim = h < FULL_LIMBS ? h : FULL_LIMBS;
                for (int i = 0; i < lim; ++i) {
                    if (limbs[i] != 0ULL) {
                        sticky = true;
                        break;
                    }
                }
            }
            if (sticky || ((q & 1ULL) != 0ULL)) {
                q += 1ULL;
            }
        }
        m = q;
    }
    int biased = (e >= -1022) ? (e + 1023) : 0;
    if (biased == 0) {
        if (m >= (1ULL << 52)) {
            biased = 1;
        }
    } else if (m >= (1ULL << 53)) {
        m >>= 1;
        biased += 1;
        if (biased == 2047) {
            return __longlong_as_double(static_cast<long long>(sign | (0x7ffULL << 52)));
        }
    }
    const uint64_t frac = m & ((1ULL << 52) - 1ULL);
    return __longlong_as_double(
        static_cast<long long>(sign | (static_cast<uint64_t>(biased) << 52) | frac));
}

__device__ double round_signed_full(uint64_t *acc) {
    const bool neg = (acc[FULL_LIMBS - 1] >> 63) != 0ULL;
    if (neg) {
        bool carry = true;
        for (int i = 0; i < FULL_LIMBS; ++i) {
            const uint64_t flipped = ~acc[i];
            const uint64_t add = carry ? 1ULL : 0ULL;
            const uint64_t s = flipped + add;
            carry = s < flipped;
            acc[i] = s;
        }
    }
    return round_dyadic_full(acc, FULL_BASE, neg);
}

__device__ void merge_bins_into_ext(int64_t *bins, uint64_t *ext) {
    repro_normalize_bins(bins);
    for (int idx = 0; idx < REPRO_LIMBS; ++idx) {
        if (bins[idx] != 0) {
            add_shifted_full(ext, static_cast<__int128>(bins[idx]), 1074 + idx * 32);
        }
    }
}

__device__ double finalize_repro_dot(int64_t *bins, uint32_t flags, int has_ext, uint64_t *ext) {
    if (has_ext) {
        if ((flags & FLAG_HAS_NAN) != 0u) {
            return __longlong_as_double(static_cast<long long>(CANONICAL_NAN_BITS));
        }
        const bool has_pos_inf = (flags & FLAG_HAS_POS_INF) != 0u;
        const bool has_neg_inf = (flags & FLAG_HAS_NEG_INF) != 0u;
        if (has_pos_inf && has_neg_inf) {
            return __longlong_as_double(static_cast<long long>(CANONICAL_NAN_BITS));
        }
        if (has_pos_inf) {
            return __longlong_as_double(0x7ff0000000000000LL);
        }
        if (has_neg_inf) {
            return __longlong_as_double(static_cast<long long>(0xfff0000000000000ULL));
        }
        merge_bins_into_ext(bins, ext);
        return round_signed_full(ext);
    }
    repro_normalize_bins(bins);
    return repro_finalize_bins(bins, flags);
}

__device__ void decode_f64_dev(double x, int &neg, uint64_t &mant, int &exp2) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    neg = (bits >> 63) != 0ULL ? 1 : 0;
    const int biased = static_cast<int>((bits >> 52) & 0x7ffULL);
    const uint64_t frac = bits & ((1ULL << 52) - 1ULL);
    if (biased == 0) {
        mant = frac;
        exp2 = -1074;
    } else {
        mant = (1ULL << 52) | frac;
        exp2 = biased - 1023 - 52;
    }
}

struct ThreadDot {
    int64_t bins[REPRO_LIMBS];
    uint32_t flags;
    int pending;
    int has_ext;
    uint64_t ext[FULL_LIMBS];
};

__device__ void thread_dot_clear(ThreadDot &a) {
    for (int i = 0; i < REPRO_LIMBS; ++i) {
        a.bins[i] = 0;
    }
    for (int i = 0; i < FULL_LIMBS; ++i) {
        a.ext[i] = 0ULL;
    }
    a.flags = 0u;
    a.pending = 0;
    a.has_ext = 0;
}

__device__ __forceinline__ bool f64_nonfinite(double x) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
    return ((bits >> 52) & 0x7ffULL) == 0x7ffULL;
}

__device__ void repro_add_prod(ThreadDot &a, double x, double y) {
    const bool special = f64_nonfinite(x) || f64_nonfinite(y) || (x == 0.0) || (y == 0.0);
    if (special) {
        repro_add_local(a.bins, &a.flags, &a.pending, __dmul_rn(x, y));
        return;
    }
    const double p = __dmul_rn(x, y);
    const uint64_t pbits = static_cast<uint64_t>(__double_as_longlong(p));
    const uint32_t p_exp = static_cast<uint32_t>((pbits >> 52) & 0x7ffULL);
    const bool fast_ok = (p_exp - 54u) < (2047u - 54u);
    if (fast_ok) {
        const double e = __fma_rn(x, y, -p);
        repro_add_local(a.bins, &a.flags, &a.pending, p);
        if (e != 0.0) {
            repro_add_local(a.bins, &a.flags, &a.pending, e);
        }
        return;
    }
    a.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
    if (a.has_ext == 0) {
        for (int i = 0; i < FULL_LIMBS; ++i) {
            a.ext[i] = 0ULL;
        }
        a.has_ext = 1;
    }
    int na = 0;
    int nb = 0;
    uint64_t ma = 0ULL;
    uint64_t mb = 0ULL;
    int ea = 0;
    int eb = 0;
    decode_f64_dev(x, na, ma, ea);
    decode_f64_dev(y, nb, mb, eb);
    __int128 prod = static_cast<__int128>(ma) * static_cast<__int128>(mb);
    if ((na ^ nb) != 0) {
        prod = -prod;
    }
    add_shifted_full(a.ext, prod, ea + eb - FULL_BASE);
}

__device__ void ext_add_inplace(uint64_t *dst, const uint64_t *src) {
    bool carry = false;
    for (int i = 0; i < FULL_LIMBS; ++i) {
        const uint64_t s1 = dst[i] + src[i];
        const bool c1 = s1 < dst[i];
        const uint64_t s2 = s1 + (carry ? 1ULL : 0ULL);
        const bool c2 = s2 < s1;
        dst[i] = s2;
        carry = c1 || c2;
    }
}

struct GpuDotPartial {
    int64_t bins[REPRO_LIMBS];
    uint32_t flags;
    int has_ext;
    uint64_t ext[FULL_LIMBS];
};

// Whole-block cooperative repro_dot. `out` receives one binary64.
__device__ void block_repro_dot(const double *x, const double *y, size_t n, double *out) {
    __shared__ int64_t s_bins[REPRO_LIMBS];
    __shared__ uint32_t s_flags;
    __shared__ unsigned int s_has_ext;
    __shared__ uint64_t s_ext[FULL_LIMBS];

    ThreadDot local;
    thread_dot_clear(local);
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n; i += static_cast<size_t>(blockDim.x)) {
        repro_add_prod(local, x[i], y[i]);
    }

    for (int i = threadIdx.x; i < REPRO_LIMBS; i += blockDim.x) {
        s_bins[i] = 0;
    }
    for (int i = threadIdx.x; i < FULL_LIMBS; i += blockDim.x) {
        s_ext[i] = 0ULL;
    }
    if (threadIdx.x == 0) {
        s_flags = 0u;
        s_has_ext = 0;
    }
    __syncthreads();
    repro_merge_local_to_shared(local.bins, local.flags, s_bins, &s_flags);
    if (local.has_ext) {
        atomicOr(&s_has_ext, 1u);
    }
    __syncthreads();

    if (s_has_ext) {
        for (int t = 0; t < blockDim.x; ++t) {
            if (threadIdx.x == t && local.has_ext) {
                ext_add_inplace(s_ext, local.ext);
            }
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        if (n == 0) {
            out[0] = 0.0;
        } else {
            out[0] = finalize_repro_dot(s_bins, s_flags, s_has_ext, s_ext);
        }
    }
    __syncthreads();
}

__global__ void repro_dot_single_block_kernel(
    const double *x, const double *y, size_t n, double *out) {
    block_repro_dot(x, y, n, out);
}

__global__ void repro_dot_stage1_kernel(
    const double *x, const double *y, size_t n, GpuDotPartial *partials) {
    __shared__ int64_t s_bins[REPRO_LIMBS];
    __shared__ uint32_t s_flags;
    __shared__ unsigned int s_has_ext;
    __shared__ uint64_t s_ext[FULL_LIMBS];

    ThreadDot local;
    thread_dot_clear(local);
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        repro_add_prod(local, x[i], y[i]);
    }

    for (int i = threadIdx.x; i < REPRO_LIMBS; i += blockDim.x) {
        s_bins[i] = 0;
    }
    for (int i = threadIdx.x; i < FULL_LIMBS; i += blockDim.x) {
        s_ext[i] = 0ULL;
    }
    if (threadIdx.x == 0) {
        s_flags = 0u;
        s_has_ext = 0;
    }
    __syncthreads();
    repro_merge_local_to_shared(local.bins, local.flags, s_bins, &s_flags);
    if (local.has_ext) {
        atomicOr(&s_has_ext, 1u);
    }
    __syncthreads();
    if (s_has_ext) {
        for (int t = 0; t < blockDim.x; ++t) {
            if (threadIdx.x == t && local.has_ext) {
                ext_add_inplace(s_ext, local.ext);
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        repro_normalize_bins(s_bins);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < REPRO_LIMBS; i += blockDim.x) {
        partials[blockIdx.x].bins[i] = s_bins[i];
    }
    for (int i = threadIdx.x; i < FULL_LIMBS; i += blockDim.x) {
        partials[blockIdx.x].ext[i] = s_ext[i];
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x].flags = s_flags;
        partials[blockIdx.x].has_ext = s_has_ext;
    }
}

__global__ void repro_dot_stage2_kernel(const GpuDotPartial *partials, int n_blocks, double *out) {
    if (threadIdx.x != 0) {
        return;
    }
    int64_t bins[REPRO_LIMBS];
    uint64_t ext[FULL_LIMBS];
    for (int i = 0; i < REPRO_LIMBS; ++i) {
        bins[i] = 0;
    }
    for (int i = 0; i < FULL_LIMBS; ++i) {
        ext[i] = 0ULL;
    }
    uint32_t flags = 0u;
    int has_ext = 0;
    for (int b = 0; b < n_blocks; ++b) {
        for (int i = 0; i < REPRO_LIMBS; ++i) {
            bins[i] += partials[b].bins[i];
        }
        flags |= partials[b].flags;
        if (partials[b].has_ext) {
            ext_add_inplace(ext, partials[b].ext);
            has_ext = 1;
        }
    }
    out[0] = finalize_repro_dot(bins, flags, has_ext, ext);
}

__global__ void repro_dot_rows_kernel(
    const double *x, const double *y, size_t rows, size_t width, double *out) {
    for (size_t row = static_cast<size_t>(blockIdx.x); row < rows; row += static_cast<size_t>(gridDim.x)) {
        block_repro_dot(x + row * width, y + row * width, width, out + row);
    }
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
static cudaError_t alloc_partials(int blocks, cudaStream_t stream, T **out) {
    void *raw = nullptr;
    const cudaError_t err = cudaMallocAsync(
        &raw, static_cast<size_t>(blocks) * sizeof(T), stream);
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

} // namespace

extern "C" {

int rgsafemath_cuda_repro_sum_f64(
    const double *d_x, size_t n, double *d_out, void *stream_ptr) {
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (n <= static_cast<size_t>(kReproBlock) * static_cast<size_t>(NORMALIZE_INTERVAL)) {
        repro_sum_single_block_kernel<<<1, kReproBlock, 0, stream>>>(d_x, n, d_out);
        return static_cast<int>(cudaGetLastError());
    }
    const int blocks = blocks_for(n);
    GpuReproPartial *partials = nullptr;
    const cudaError_t alloc_err = alloc_partials(blocks, stream, &partials);
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return static_cast<int>(alloc_err);
    }
    repro_sum_stage1_kernel<<<blocks, kReproBlock, 0, stream>>>(d_x, n, partials);
    repro_sum_stage2_kernel<<<1, kReproBlock, 0, stream>>>(partials, blocks, d_out);
    return finish_async_scratch(partials, stream, cudaGetLastError());
}

int rgsafemath_cuda_repro_sum_rows_f64(
    const double *d_x, size_t rows, size_t width, double *d_out, void *stream_ptr) {
    if (rows == 0) return 0;
    if (rows == 1) {
        return rgsafemath_cuda_repro_sum_f64(d_x, width, d_out, stream_ptr);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    repro_sum_rows_kernel<<<row_grid(rows), kReproBlock, 0, stream>>>(d_x, rows, width, d_out);
    return static_cast<int>(cudaGetLastError());
}

int rgsafemath_cuda_repro_dot_f64(
    const double *d_x, const double *d_y, size_t n, double *d_out, void *stream_ptr) {
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    if (n <= static_cast<size_t>(kReproBlock) * static_cast<size_t>(NORMALIZE_INTERVAL)) {
        repro_dot_single_block_kernel<<<1, kReproBlock, 0, stream>>>(d_x, d_y, n, d_out);
        return static_cast<int>(cudaGetLastError());
    }
    const int blocks = blocks_for(n);
    GpuDotPartial *partials = nullptr;
    const cudaError_t alloc_err = alloc_partials(blocks, stream, &partials);
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return static_cast<int>(alloc_err);
    }
    repro_dot_stage1_kernel<<<blocks, kReproBlock, 0, stream>>>(d_x, d_y, n, partials);
    repro_dot_stage2_kernel<<<1, 1, 0, stream>>>(partials, blocks, d_out);
    return finish_async_scratch(partials, stream, cudaGetLastError());
}

int rgsafemath_cuda_repro_dot_rows_f64(
    const double *d_x, const double *d_y, size_t rows, size_t width, double *d_out, void *stream_ptr) {
    if (rows == 0) return 0;
    if (rows == 1) {
        return rgsafemath_cuda_repro_dot_f64(d_x, d_y, width, d_out, stream_ptr);
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    repro_dot_rows_kernel<<<row_grid(rows), kReproBlock, 0, stream>>>(d_x, d_y, rows, width, d_out);
    return static_cast<int>(cudaGetLastError());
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

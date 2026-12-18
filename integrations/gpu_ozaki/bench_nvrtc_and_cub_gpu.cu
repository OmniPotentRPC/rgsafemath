// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// RTX 5070 receipt: NVRTC Q16.112 vs nvcc AOT, GPU LinLCB over ReproAcc arms,
// and ReproAcc vs CUB DeviceReduce::Sum with gpu_to_gpu determinism.
//
//   nvcc -O3 -std=c++17 --fmad=false -arch=sm_120
//   -Xcompiler -Wall -Xcompiler -Wextra -Xcompiler -ffp-contract=off
//   integrations/gpu_ozaki/bench_nvrtc_and_cub_gpu.cu -lnvrtc -lcuda
//   -o /tmp/bench_nvrtc_and_cub_gpu

#include "rgsafemath_nvrtc_jit.hpp"

#include <cub/device/device_reduce.cuh>
#include <cuda/execution>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using rgsm::nvrtc_jit::FetchMode;
using rgsm::nvrtc_jit::NvrtcJit;
using rgsm::nvrtc_jit::Q112Tables;
using rgsm::nvrtc_jit::build_q112_tables;
using rgsm::nvrtc_jit::cpu_repro_sum;
using rgsm::nvrtc_jit::f64_to_bits;
using rgsm::nvrtc_jit::host_crt_rn;
using rgsm::nvrtc_jit::host_quantize_residues;
using rgsm::nvrtc_jit::kCanonicalNanBits;
using rgsm::nvrtc_jit::kScaleNonFinite;

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _st = (expr);                                                        \
        if (_st != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(_st), __FILE__, __LINE__); \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

__constant__ Q112Tables g_aot_q112;

__device__ __forceinline__ unsigned aot_u64_mod(unsigned long long u, unsigned m, unsigned long long inv) {
    unsigned long long q = __umul64hi(u, inv);
    unsigned long long rem = u - q * static_cast<unsigned long long>(m);
    if (rem >= m) {
        rem -= m;
    }
    if (rem >= m) {
        rem -= m;
    }
    return static_cast<unsigned>(rem);
}

__device__ __forceinline__ unsigned aot_pow2_mod(int e, unsigned m) {
    unsigned res = 1u;
    unsigned base = 2u % m;
    while (e > 0) {
        if (e & 1) {
            res = (res * base) % m;
        }
        base = (base * base) % m;
        e >>= 1;
    }
    return res;
}

__global__ void aot_q112_quantize(
    const double* __restrict__ A, const int* __restrict__ alpha, int rows, int cols, signed char* __restrict__ out) {
    int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= rows || col >= cols) {
        return;
    }
    const int s = g_aot_q112.s;
    unsigned long long stride = static_cast<unsigned long long>(rows) * static_cast<unsigned long long>(cols);
    unsigned long long idx =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(cols) + static_cast<unsigned long long>(col);
    double x = A[idx];
    int a = alpha[row];
    unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(x));
    int sign = static_cast<int>(bits >> 63);
    int exp_raw = static_cast<int>((bits >> 52) & 0x7ffULL);
    unsigned long long frac = bits & 0x000fffffffffffffULL;
    if ((exp_raw == 0 && frac == 0ULL) || exp_raw == 0x7ff || a == kScaleNonFinite) {
        for (int r = 0; r < s; ++r) {
            out[static_cast<unsigned long long>(r) * stride + idx] = 0;
        }
        return;
    }
    unsigned long long mant = (exp_raw == 0) ? frac : (frac | (1ULL << 52));
    int e = (exp_raw == 0) ? -1074 : (exp_raw - 1075);
    int sh = e + a;
    if (sh < 0) {
        int rsh = -sh;
        unsigned long long u = 0ULL;
        if (rsh <= 53) {
            unsigned long long qv = (rsh < 64) ? (mant >> rsh) : 0ULL;
            unsigned long long half_bit = 1ULL << (rsh - 1);
            unsigned long long remb = mant & ((1ULL << rsh) - 1ULL);
            if (remb > half_bit || (remb == half_bit && (qv & 1ULL))) {
                qv += 1ULL;
            }
            u = qv;
        }
        for (int r = 0; r < s; ++r) {
            unsigned m = static_cast<unsigned>(g_aot_q112.m[r]);
            int rem = static_cast<int>(aot_u64_mod(u, m, g_aot_q112.inv64[r]));
            if (sign && rem != 0) {
                rem = static_cast<int>(m) - rem;
            }
            if (m == 256u) {
                if (rem >= 128) {
                    rem -= 256;
                }
            } else {
                int half_m = g_aot_q112.half_m[r];
                if (rem > half_m) {
                    rem -= static_cast<int>(m);
                }
                if (rem < -half_m) {
                    rem += static_cast<int>(m);
                }
            }
            out[static_cast<unsigned long long>(r) * stride + idx] = static_cast<signed char>(rem);
        }
    } else {
        for (int r = 0; r < s; ++r) {
            unsigned m = static_cast<unsigned>(g_aot_q112.m[r]);
            int rem = 0;
            if (m == 256u) {
                rem = (sh >= 8) ? 0 : static_cast<int>((mant << sh) & 255ULL);
                if (sign && rem != 0) {
                    rem = 256 - rem;
                }
                if (rem >= 128) {
                    rem -= 256;
                }
            } else {
                unsigned m_rem = aot_u64_mod(mant, m, g_aot_q112.inv64[r]);
                unsigned p2 = aot_pow2_mod(sh, m);
                rem = static_cast<int>((m_rem * p2) % m);
                if (sign) {
                    rem = -rem;
                }
                int half_m = g_aot_q112.half_m[r];
                if (rem > half_m) {
                    rem -= static_cast<int>(m);
                }
                if (rem < -half_m) {
                    rem += static_cast<int>(m);
                }
            }
            out[static_cast<unsigned long long>(r) * stride + idx] = static_cast<signed char>(rem);
        }
    }
}

__device__ __forceinline__ double aot_dadd(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double aot_dmul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double aot_dfma(double a, double b, double c) { return __fma_rn(a, b, c); }

struct AotDD {
    double hi;
    double lo;
};

__device__ __forceinline__ AotDD aot_two_sum(double a, double b) {
    double s = aot_dadd(a, b);
    double bb = aot_dadd(s, -a);
    double e = aot_dadd(aot_dadd(a, -aot_dadd(s, -bb)), aot_dadd(b, -bb));
    AotDD d;
    d.hi = s;
    d.lo = e;
    return d;
}

__device__ __forceinline__ AotDD aot_fast_two_sum(double a, double b) {
    double s = aot_dadd(a, b);
    double e = aot_dadd(b, -aot_dadd(s, -a));
    AotDD d;
    d.hi = s;
    d.lo = e;
    return d;
}

__device__ __forceinline__ AotDD aot_two_prod(double a, double b) {
    double p = aot_dmul(a, b);
    double e = aot_dfma(a, b, -p);
    AotDD d;
    d.hi = p;
    d.lo = e;
    return d;
}

__device__ __forceinline__ AotDD aot_dd_add(AotDD a, AotDD b) {
    AotDD s = aot_two_sum(a.hi, b.hi);
    AotDD t = aot_two_sum(a.lo, b.lo);
    s.lo = aot_dadd(s.lo, t.hi);
    s = aot_fast_two_sum(s.hi, s.lo);
    s.lo = aot_dadd(s.lo, t.lo);
    return aot_fast_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ AotDD aot_dd_mul(AotDD a, AotDD b) {
    AotDD p = aot_two_prod(a.hi, b.hi);
    p.lo = aot_dfma(a.hi, b.lo, aot_dfma(a.lo, b.hi, p.lo));
    return aot_fast_two_sum(p.hi, p.lo);
}

__global__ void aot_q112_crt(
    const int* __restrict__ C_mod,
    const int* __restrict__ alpha,
    const int* __restrict__ beta,
    int M,
    int N,
    double* __restrict__ C_hi) {
    int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= M || col >= N) {
        return;
    }
    const int s = g_aot_q112.s;
    unsigned long long tot = static_cast<unsigned long long>(M) * static_cast<unsigned long long>(N);
    unsigned long long idx =
        static_cast<unsigned long long>(row) * static_cast<unsigned long long>(N) + static_cast<unsigned long long>(col);
    int a_sh = alpha[row];
    int b_sh = beta[col];
    if (a_sh == kScaleNonFinite || b_sh == kScaleNonFinite) {
        C_hi[idx] = __longlong_as_double(static_cast<long long>(kCanonicalNanBits));
        return;
    }
    long long acc_hi = 0;
    unsigned long long acc_lo = 0ULL;
    for (int r = 0; r < s; ++r) {
        int m = g_aot_q112.m[r];
        int half_m = g_aot_q112.half_m[r];
        long long barrett39 = g_aot_q112.barrett39[r];
        unsigned long long o_lo = g_aot_q112.omega_lo[r];
        unsigned long long o_hi = g_aot_q112.omega_hi[r];
        int c_raw = C_mod[static_cast<unsigned long long>(r) * tot + idx];
        long long q = (static_cast<long long>(c_raw) * barrett39) >> 39;
        int c_hat = static_cast<int>(static_cast<long long>(c_raw) - static_cast<long long>(static_cast<int>(q)) * static_cast<long long>(m));
        if (c_hat > half_m) {
            c_hat -= m;
        }
        if (c_hat > half_m) {
            c_hat -= m;
        }
        if (c_hat < -half_m) {
            c_hat += m;
        }
        if (c_hat < -half_m) {
            c_hat += m;
        }
        if (m == 256 && c_hat == 128) {
            c_hat = -128;
        }
        int mag = (c_hat < 0) ? -c_hat : c_hat;
        unsigned long long u_lo = o_lo * static_cast<unsigned long long>(mag);
        unsigned long long u_hi = o_hi * static_cast<unsigned long long>(mag) + __umul64hi(o_lo, static_cast<unsigned long long>(mag));
        if (c_hat >= 0) {
            unsigned long long old_lo = acc_lo;
            acc_lo += u_lo;
            acc_hi += static_cast<long long>(u_hi) + (acc_lo < old_lo ? 1LL : 0LL);
        } else {
            unsigned long long old_lo = acc_lo;
            acc_lo -= u_lo;
            acc_hi -= static_cast<long long>(u_hi) + (old_lo < u_lo ? 1LL : 0LL);
        }
    }
    long long frac_hi = (acc_hi << 16) >> 16;
    int shift = -(a_sh + b_sh);
    if (frac_hi == 0 && acc_lo == 0ULL) {
        C_hi[idx] = 0.0;
        return;
    }
    unsigned long long sign_bit = (frac_hi < 0) ? (1ULL << 63) : 0ULL;
    unsigned long long mag_lo = (frac_hi < 0) ? (~acc_lo + 1ULL) : acc_lo;
    unsigned long long mag_hi = (frac_hi < 0)
                                    ? (static_cast<unsigned long long>(~frac_hi) + (mag_lo == 0ULL ? 1ULL : 0ULL))
                                    : static_cast<unsigned long long>(frac_hi);
    unsigned long long hi64 = 0;
    unsigned long long lo64 = 0;
    int exp_f = 0;
    if (mag_hi != 0ULL) {
        int lz = __clzll(mag_hi);
        hi64 = (mag_hi << lz) | ((lz > 0) ? (mag_lo >> (64 - lz)) : 0ULL);
        lo64 = (lz > 0) ? (mag_lo << lz) : 0ULL;
        exp_f = 15 - lz;
    } else {
        int lz = __clzll(mag_lo);
        hi64 = mag_lo << lz;
        lo64 = 0ULL;
        exp_f = -49 - lz;
    }
    int e_hi = exp_f + shift;
    double p_hi_c = g_aot_q112.p_hi;
    double p_lo_c = g_aot_q112.p_lo;
    if (e_hi >= -900 && e_hi <= 700) {
        unsigned long long mant_hi = (hi64 >> 11) & 0x000fffffffffffffULL;
        double f_hi = __longlong_as_double(static_cast<long long>(
            sign_bit | (static_cast<unsigned long long>(1023 + e_hi) << 52) | mant_hi));
        unsigned long long rem53 = ((hi64 & 0x7ffULL) << 42) | (lo64 >> 22);
        double f_lo = 0.0;
        if (rem53 != 0ULL) {
            int rlz = __clzll(rem53);
            int e_lo = e_hi - 42 - rlz;
            if (e_lo >= -1020) {
                unsigned long long mant_lo = ((rem53 << rlz) >> 11) & 0x000fffffffffffffULL;
                f_lo = __longlong_as_double(static_cast<long long>(
                    sign_bit | (static_cast<unsigned long long>(1023 + e_lo) << 52) | mant_lo));
            }
        }
        double p_hi = aot_dmul(f_hi, p_hi_c);
        double p_err = aot_dfma(f_hi, p_hi_c, -p_hi);
        double p_lo = aot_dfma(f_hi, p_lo_c, aot_dfma(f_lo, p_hi_c, p_err));
        C_hi[idx] = aot_dadd(p_hi, p_lo);
        return;
    }
    double t0 = static_cast<double>(frac_hi) * 0x1p-48;
    double t1 = static_cast<double>(acc_lo >> 32) * 0x1p-80;
    double t2 = static_cast<double>(acc_lo & 0xffffffffULL) * 0x1p-112;
    AotDD f = aot_dd_add(aot_two_sum(t0, t1), AotDD{t2, 0.0});
    AotDD prod = aot_dd_mul(f, AotDD{p_hi_c, p_lo_c});
    C_hi[idx] = aot_dadd(::ldexp(prod.hi, shift), ::ldexp(prod.lo, shift));
}

struct TimePair {
    double aot_ms;
    double jit_ms;
};

template <typename Fa, typename Fj>
TimePair paired_median(Fa&& aot, Fj&& jit, int warm, int reps) {
    for (int i = 0; i < warm; ++i) {
        aot();
        jit();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> as(static_cast<std::size_t>(reps));
    std::vector<float> js(static_cast<std::size_t>(reps));
    cudaEvent_t ev0;
    cudaEvent_t ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < reps; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0));
        aot();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&as[static_cast<std::size_t>(i)], ev0, ev1));
        CUDA_CHECK(cudaEventRecord(ev0));
        jit();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&js[static_cast<std::size_t>(i)], ev0, ev1));
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    std::sort(as.begin(), as.end());
    std::sort(js.begin(), js.end());
    TimePair tp;
    tp.aot_ms = as[as.size() / 2];
    tp.jit_ms = js[js.size() / 2];
    return tp;
}

template <typename F>
double median_ms(F&& fn, int warm, int reps) {
    for (int i = 0; i < warm; ++i) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> s(static_cast<std::size_t>(reps));
    cudaEvent_t ev0;
    cudaEvent_t ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < reps; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&s[static_cast<std::size_t>(i)], ev0, ev1));
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    std::sort(s.begin(), s.end());
    return s[s.size() / 2];
}

double one_event_ms(const std::function<void()>& fn) {
    cudaEvent_t ev0;
    cudaEvent_t ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    fn();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return static_cast<double>(ms);
}

unsigned long long ordered_u64(unsigned long long u) {
    if ((u & 0x8000000000000000ULL) != 0ULL) {
        return ~u;
    }
    return u ^ 0x8000000000000000ULL;
}

long long ulp_distance(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) {
        return 0;
    }
    unsigned long long ua = ordered_u64(f64_to_bits(a));
    unsigned long long ub = ordered_u64(f64_to_bits(b));
    return static_cast<long long>(ua > ub ? ua - ub : ub - ua);
}

double abs_err(double got, double ref) {
    if (std::isnan(got) && std::isnan(ref)) {
        return 0.0;
    }
    if (!std::isfinite(got) || !std::isfinite(ref)) {
        if (f64_to_bits(got) == f64_to_bits(ref)) {
            return 0.0;
        }
        return std::numeric_limits<double>::infinity();
    }
    return std::fabs(got - ref);
}

void upload_tables(const Q112Tables& t) {
    CUDA_CHECK(cudaMemcpyToSymbol(g_aot_q112, &t, sizeof(Q112Tables)));
}

std::string hex_u64(unsigned long long u) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", u);
    return std::string(buf);
}

const char* tf(bool v) { return v ? "true" : "false"; }

void json_num(std::ostream& o, double x) {
    if (!std::isfinite(x)) {
        o << "null";
        return;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", x);
    o << buf;
}

}  // namespace

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "/tmp/gpu_nvrtc_cub_rtx5070.json";
    try {
        NvrtcJit jit;
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("device %s sm_%d%d cuda_runtime %d\n", prop.name, prop.major, prop.minor, jit.runtime_version());

        const int q_rows = 2048;
        const int q_cols = 256;
        const int c_n = 2048;
        const int s_list[] = {8, 10, 12, 14};
        const int bx = 32;
        const int by = 8;
        const std::size_t q_panel = static_cast<std::size_t>(q_rows) * static_cast<std::size_t>(q_cols);
        const std::size_t c_tot = static_cast<std::size_t>(c_n) * static_cast<std::size_t>(c_n);

        std::vector<double> hA(q_panel);
        std::vector<int> h_alpha(static_cast<std::size_t>(q_rows));
        std::mt19937 rng(0xC0FFEEU);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        for (std::size_t i = 0; i < hA.size(); ++i) {
            hA[i] = unit(rng) * std::ldexp(1.0, static_cast<int>(i % 40) - 20);
        }
        hA[0] = 0.0;
        hA[1] = -0.0;
        hA[2] = std::numeric_limits<double>::infinity();
        hA[3] = std::numeric_limits<double>::quiet_NaN();
        hA[4] = std::ldexp(1.0, -1074);
        hA[5] = 1e16;
        hA[6] = -1e16;
        for (int r = 0; r < q_rows; ++r) {
            h_alpha[static_cast<std::size_t>(r)] = 8 + (r % 70);
        }
        h_alpha[0] = kScaleNonFinite;
        h_alpha[3] = 120;

        std::vector<int> h_beta(static_cast<std::size_t>(c_n));
        std::vector<int> h_calpha(static_cast<std::size_t>(c_n));
        for (int i = 0; i < c_n; ++i) {
            h_calpha[static_cast<std::size_t>(i)] = (i % 17) - 4;
            h_beta[static_cast<std::size_t>(i)] = (i % 23) - 6;
        }
        h_calpha[1] = 1800;
        h_beta[1] = 1800;
        h_calpha[2] = kScaleNonFinite;

        std::vector<int> h_cmod(14ULL * c_tot);
        std::uniform_int_distribution<int> any_i(std::numeric_limits<int>::min() / 4, std::numeric_limits<int>::max() / 4);
        for (std::size_t i = 0; i < h_cmod.size(); ++i) {
            h_cmod[i] = any_i(rng);
        }

        double *dA = nullptr;
        int *d_alpha = nullptr;
        int *d_calpha = nullptr;
        int *d_beta = nullptr;
        signed char *d_q_aot = nullptr;
        signed char *d_q_jit = nullptr;
        int *d_cmod = nullptr;
        double *d_c_aot = nullptr;
        double *d_c_jit = nullptr;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_alpha, h_alpha.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_calpha, h_calpha.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_beta, h_beta.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_q_aot, 14ULL * q_panel));
        CUDA_CHECK(cudaMalloc(&d_q_jit, 14ULL * q_panel));
        CUDA_CHECK(cudaMalloc(&d_cmod, h_cmod.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_c_aot, c_tot * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_c_jit, c_tot * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_calpha, h_calpha.data(), h_calpha.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cmod, h_cmod.data(), h_cmod.size() * sizeof(int), cudaMemcpyHostToDevice));

        std::ostringstream qjson;
        qjson << "[\n";
        bool all_exact = true;
        for (int si = 0; si < 4; ++si) {
            int s = s_list[si];
            Q112Tables tables = build_q112_tables(s);
            upload_tables(tables);
            jit.q112_quantize(s, bx, by, FetchMode::ForceNvrtc);
            double cold_q = jit.last_nvrtc_ms();
            jit.q112_quantize(s, bx, by, FetchMode::PreferCache);
            double warm_q = jit.last_ms();
            const char* warm_q_origin = jit.last_origin();
            jit.clear_memory();
            jit.q112_quantize(s, bx, by, FetchMode::PreferCache);
            double disk_q = jit.last_ms();
            const char* disk_q_origin = jit.last_origin();

            jit.q112_crt(s, bx, by, FetchMode::ForceNvrtc);
            double cold_c = jit.last_nvrtc_ms();
            jit.q112_crt(s, bx, by, FetchMode::PreferCache);
            double warm_c = jit.last_ms();
            jit.clear_memory();
            double disk_c = 0.0;
            const char* disk_c_origin = "none";
            {
                jit.q112_crt(s, bx, by, FetchMode::PreferCache);
                disk_c = jit.last_ms();
                disk_c_origin = jit.last_origin();
            }
            // Re-fetch after every clear_memory so the modules we launch are live.
            const auto& kq2 = jit.q112_quantize(s, bx, by, FetchMode::PreferCache);
            const auto& kc2 = jit.q112_crt(s, bx, by, FetchMode::PreferCache);

            dim3 block(bx, by);
            dim3 grid_q((q_cols + bx - 1) / bx, (q_rows + by - 1) / by);
            int rows_i = q_rows;
            int cols_i = q_cols;
            auto launch_aot_q = [&]() {
                aot_q112_quantize<<<grid_q, block>>>(dA, d_alpha, rows_i, cols_i, d_q_aot);
            };
            auto launch_jit_q = [&]() {
                void* args[] = {&dA, &d_alpha, &rows_i, &cols_i, &d_q_jit};
                jit.launch(kq2, grid_q, block, args);
            };
            launch_aot_q();
            launch_jit_q();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaGetLastError());
            std::vector<signed char> hq(static_cast<std::size_t>(s) * q_panel);
            std::vector<signed char> hj(hq.size());
            CUDA_CHECK(cudaMemcpy(hq.data(), d_q_aot, hq.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hj.data(), d_q_jit, hj.size(), cudaMemcpyDeviceToHost));
            long long q_mis = 0;
            std::vector<int> host_res(static_cast<std::size_t>(s));
            for (int row = 0; row < q_rows; ++row) {
                for (int col = 0; col < q_cols; ++col) {
                    std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(q_cols) + static_cast<std::size_t>(col);
                    host_quantize_residues(hA[idx], h_alpha[static_cast<std::size_t>(row)], tables, host_res.data());
                    for (int r = 0; r < s; ++r) {
                        signed char want = static_cast<signed char>(host_res[static_cast<std::size_t>(r)]);
                        std::size_t o = static_cast<std::size_t>(r) * q_panel + idx;
                        if (hq[o] != want || hj[o] != want) {
                            if (q_mis < 4) {
                                std::fprintf(stderr, "quant mismatch s=%d r=%d idx=%zu aot %d jit %d host %d\n",
                                             s, r, idx, (int)hq[o], (int)hj[o], (int)want);
                            }
                            ++q_mis;
                        }
                    }
                }
            }

            dim3 grid_c((c_n + bx - 1) / bx, (c_n + by - 1) / by);
            int Mn = c_n;
            int Nn = c_n;
            auto launch_aot_c = [&]() { aot_q112_crt<<<grid_c, block>>>(d_cmod, d_calpha, d_beta, Mn, Nn, d_c_aot); };
            auto launch_jit_c = [&]() {
                int Kdummy = 0;
                double* a_orig = nullptr;
                double* b_orig = nullptr;
                void* args[] = {&d_cmod, &d_calpha, &d_beta, &Mn, &Nn, &Kdummy, &a_orig, &b_orig, &d_c_jit};
                jit.launch(kc2, grid_c, block, args);
            };
            launch_aot_c();
            launch_jit_c();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaGetLastError());
            std::vector<double> ca(c_tot);
            std::vector<double> cj(c_tot);
            CUDA_CHECK(cudaMemcpy(ca.data(), d_c_aot, c_tot * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cj.data(), d_c_jit, c_tot * sizeof(double), cudaMemcpyDeviceToHost));
            long long c_mis = 0;
            const std::size_t stride = 64;
            for (std::size_t idx = 0; idx < c_tot; idx += stride) {
                int row = static_cast<int>(idx / static_cast<std::size_t>(c_n));
                int col = static_cast<int>(idx % static_cast<std::size_t>(c_n));
                double want = host_crt_rn(h_cmod.data(), idx, c_tot, h_calpha[static_cast<std::size_t>(row)],
                                          h_beta[static_cast<std::size_t>(col)], tables);
                if (f64_to_bits(ca[idx]) != f64_to_bits(want) || f64_to_bits(cj[idx]) != f64_to_bits(want)) {
                    if (c_mis < 4) {
                        std::fprintf(stderr, "crt mismatch s=%d idx=%zu aot %s jit %s host %s\n", s, idx,
                                     hex_u64(f64_to_bits(ca[idx])).c_str(), hex_u64(f64_to_bits(cj[idx])).c_str(),
                                     hex_u64(f64_to_bits(want)).c_str());
                    }
                    ++c_mis;
                }
            }
            for (std::size_t idx = 0; idx < c_tot; ++idx) {
                if (f64_to_bits(ca[idx]) != f64_to_bits(cj[idx])) {
                    if (c_mis < 8) {
                        std::fprintf(stderr, "crt aot/jit s=%d idx=%zu aot %s jit %s\n", s, idx,
                                     hex_u64(f64_to_bits(ca[idx])).c_str(), hex_u64(f64_to_bits(cj[idx])).c_str());
                    }
                    ++c_mis;
                }
            }

            TimePair tq = paired_median(launch_aot_q, launch_jit_q, 2, 7);
            TimePair tc = paired_median(launch_aot_c, launch_jit_c, 2, 7);
            CUDA_CHECK(cudaGetLastError());
            bool exact = (q_mis == 0 && c_mis == 0);
            all_exact = all_exact && exact;
            if (si) {
                qjson << ",\n";
            }
            qjson << "    {\"s\": " << s << ", \"rows\": " << q_rows << ", \"quantize_cols\": " << q_cols
                  << ", \"crt_n\": " << c_n << ", \"bit_exact\": " << tf(exact) << ", \"quantize_mismatches\": " << q_mis
                  << ", \"crt_mismatches\": " << c_mis << ", \"cold_nvrtc_quantize_ms\": ";
            json_num(qjson, cold_q);
            qjson << ", \"warm_cache_hit_quantize_ms\": ";
            json_num(qjson, warm_q);
            qjson << ", \"warm_quantize_origin\": \"" << warm_q_origin << "\", \"disk_cache_hit_quantize_ms\": ";
            json_num(qjson, disk_q);
            qjson << ", \"disk_quantize_origin\": \"" << disk_q_origin << "\", \"cold_nvrtc_crt_ms\": ";
            json_num(qjson, cold_c);
            qjson << ", \"warm_cache_hit_crt_ms\": ";
            json_num(qjson, warm_c);
            qjson << ", \"disk_cache_hit_crt_ms\": ";
            json_num(qjson, disk_c);
            qjson << ", \"disk_crt_origin\": \"" << disk_c_origin << "\", \"aot_quantize_ms\": ";
            json_num(qjson, tq.aot_ms);
            qjson << ", \"jit_quantize_ms\": ";
            json_num(qjson, tq.jit_ms);
            qjson << ", \"aot_crt_ms\": ";
            json_num(qjson, tc.aot_ms);
            qjson << ", \"jit_crt_ms\": ";
            json_num(qjson, tc.jit_ms);
            qjson << "}";
            std::printf("q112 s=%d exact=%d q_mis=%lld c_mis=%lld cold_q=%.3f ms jit_q=%.4f aot_q=%.4f jit_c=%.4f aot_c=%.4f\n",
                        s, (int)exact, q_mis, c_mis, cold_q, tq.jit_ms, tq.aot_ms, tc.jit_ms, tc.aot_ms);
        }
        qjson << "\n  ]";

        cudaFree(dA);
        cudaFree(d_alpha);
        cudaFree(d_calpha);
        cudaFree(d_beta);
        cudaFree(d_q_aot);
        cudaFree(d_q_jit);
        cudaFree(d_cmod);
        cudaFree(d_c_aot);
        cudaFree(d_c_jit);

        // ----- ReproAcc bandit -----
        struct Shape {
            unsigned long long rows;
            unsigned long long width;
        };
        const Shape shapes[3] = {{1ULL, 1000000ULL}, {256ULL, 4096ULL}, {4096ULL, 256ULL}};
        double* dX = nullptr;
        double* dY = nullptr;
        const unsigned long long max_elems = 4096ULL * 4096ULL;
        CUDA_CHECK(cudaMalloc(&dX, max_elems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dY, 4096ULL * sizeof(double)));

        auto specials_ok = [&](const rgsm::nvrtc_jit::CachedKernel& kern, int block) -> bool {
            struct Case {
                std::vector<double> v;
            };
            std::vector<std::vector<double>> cases;
            cases.push_back({1e16, 1.0, -1e16, 2.0, std::ldexp(1.0, -1074), std::ldexp(1.0, 500), -std::ldexp(1.0, 500)});
            cases.push_back({-0.0, -0.0});
            cases.push_back({-0.0, 0.0, 1.0});
            double payload = 0.0;
            unsigned long long pb = 0x7ff0000000000001ULL;
            std::memcpy(&payload, &pb, sizeof(payload));
            cases.push_back({payload, 4.0});
            cases.push_back({std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(), 1.0});
            cases.push_back({std::numeric_limits<double>::infinity(), 3.0});
            cases.push_back({std::numeric_limits<double>::max(), std::numeric_limits<double>::max()});
            cases.push_back({std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(), 42.0});
            for (const auto& v : cases) {
                CUDA_CHECK(cudaMemcpy(dX, v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice));
                unsigned long long rows = 1;
                unsigned long long width = v.size();
                void* args[] = {&dX, &rows, &width, &dY};
                jit.launch(kern, dim3(1), dim3(block), args);
                CUDA_CHECK(cudaDeviceSynchronize());
                double got = 0.0;
                CUDA_CHECK(cudaMemcpy(&got, dY, sizeof(double), cudaMemcpyDeviceToHost));
                double want = cpu_repro_sum(v.data(), v.size());
                if (f64_to_bits(got) != f64_to_bits(want)) {
                    std::fprintf(stderr, "special mismatch got %s want %s\n", hex_u64(f64_to_bits(got)).c_str(),
                                 hex_u64(f64_to_bits(want)).c_str());
                    return false;
                }
            }
            return true;
        };

        std::ostringstream bjson;
        bjson << "[\n";
        bool bandit_exact = true;
        for (int sh = 0; sh < 3; ++sh) {
            unsigned long long rows = shapes[sh].rows;
            unsigned long long width = shapes[sh].width;
            std::size_t n = static_cast<std::size_t>(rows * width);
            std::vector<double> hx(n);
            std::mt19937 rngs(1000u + static_cast<unsigned>(sh) * 17u);
            std::uniform_real_distribution<double> ud(-1.0, 1.0);
            for (std::size_t i = 0; i < n; ++i) {
                hx[i] = ud(rngs);
            }
            if (n > 8) {
                hx[0] = 1e16;
                hx[1] = 1.0;
                hx[2] = -1e16;
                hx[3] = std::ldexp(1.0, -400);
                hx[4] = -std::ldexp(1.0, -400);
                hx[5] = std::ldexp(1.0, 400);
                hx[6] = -std::ldexp(1.0, 400);
            }
            std::vector<double> href(static_cast<std::size_t>(rows));
            for (unsigned long long r = 0; r < rows; ++r) {
                href[static_cast<std::size_t>(r)] =
                    cpu_repro_sum(hx.data() + static_cast<std::size_t>(r * width), static_cast<std::size_t>(width));
            }
            CUDA_CHECK(cudaMemcpy(dX, hx.data(), n * sizeof(double), cudaMemcpyHostToDevice));
            long long mismatches = 0;
            bool specials = true;
            int arms_tested = 0;
            for (int a = 0; a < rgsm::nvrtc_jit::kBanditArms; ++a) {
                rgsm::nvrtc_jit::GpuBayesianBandit probe;
                const auto& spec = probe.arm(a);
                const auto& kern = jit.repro_rows(spec.block_size, spec.items_per_thread, spec.stage_strategy, FetchMode::PreferCache);
                if (sh == 0) {
                    specials = specials && specials_ok(kern, spec.block_size);
                    CUDA_CHECK(cudaMemcpy(dX, hx.data(), n * sizeof(double), cudaMemcpyHostToDevice));
                }
                unsigned long long rows_l = rows;
                unsigned long long width_l = width;
                void* args[] = {&dX, &rows_l, &width_l, &dY};
                unsigned grid = static_cast<unsigned>(rows > 65535ULL ? 65535ULL : rows);
                jit.launch(kern, dim3(grid), dim3(spec.block_size), args);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaGetLastError());
                std::vector<double> hy(static_cast<std::size_t>(rows));
                CUDA_CHECK(cudaMemcpy(hy.data(), dY, rows * sizeof(double), cudaMemcpyDeviceToHost));
                for (unsigned long long r = 0; r < rows; ++r) {
                    if (f64_to_bits(hy[static_cast<std::size_t>(r)]) != f64_to_bits(href[static_cast<std::size_t>(r)])) {
                        if (mismatches < 4) {
                            std::fprintf(stderr, "repro arm %d row %llu got %s want %s\n", a, rows_l == 0 ? 0 : r,
                                         hex_u64(f64_to_bits(hy[static_cast<std::size_t>(r)])).c_str(),
                                         hex_u64(f64_to_bits(href[static_cast<std::size_t>(r)])).c_str());
                        }
                        ++mismatches;
                    }
                }
                ++arms_tested;
            }
            std::vector<double> rev(hx.rbegin(), hx.rend());
            if (rows == 1ULL) {
                double rev_ref = cpu_repro_sum(rev.data(), rev.size());
                if (f64_to_bits(rev_ref) != f64_to_bits(href[0])) {
                    std::fprintf(stderr, "cpu repro not order invariant\n");
                    ++mismatches;
                }
            }
            bool exact = mismatches == 0 && specials;
            bandit_exact = bandit_exact && exact;

            rgsm::nvrtc_jit::GpuBayesianBandit bandit;
            std::ostringstream traj;
            traj << "[";
            const int pulls = 24;
            for (int p = 0; p < pulls; ++p) {
                rgsm::nvrtc_jit::BanditScore sc;
                int arm = bandit.select(static_cast<double>(rows), static_cast<double>(width), &sc);
                const auto& spec = bandit.arm(arm);
                const auto& kern = jit.repro_rows(spec.block_size, spec.items_per_thread, spec.stage_strategy, FetchMode::PreferCache);
                unsigned long long rows_l = rows;
                unsigned long long width_l = width;
                auto launch = [&]() {
                    void* args[] = {&dX, &rows_l, &width_l, &dY};
                    unsigned grid = static_cast<unsigned>(rows > 65535ULL ? 65535ULL : rows);
                    jit.launch(kern, dim3(grid), dim3(spec.block_size), args);
                };
                double ms = one_event_ms(launch);
                bandit.update(arm, static_cast<double>(rows), static_cast<double>(width), ms);
                if (p) {
                    traj << ", ";
                }
                traj << "{\"pull\": " << p << ", \"arm\": " << arm << ", \"block\": " << spec.block_size
                     << ", \"items\": " << spec.items_per_thread << ", \"stage\": " << spec.stage_strategy
                     << ", \"elapsed_ms\": ";
                json_num(traj, ms);
                traj << ", \"lcb\": ";
                json_num(traj, sc.lcb);
                traj << "}";
            }
            traj << "]";
            int chosen = bandit.exploit(static_cast<double>(rows), static_cast<double>(width));
            int def = bandit.default_index();
            const auto& ch = bandit.arm(chosen);
            const auto& df = bandit.arm(def);
            const auto& kch = jit.repro_rows(ch.block_size, ch.items_per_thread, ch.stage_strategy, FetchMode::PreferCache);
            const auto& kdf = jit.repro_rows(df.block_size, df.items_per_thread, df.stage_strategy, FetchMode::PreferCache);
            unsigned long long rows_l = rows;
            unsigned long long width_l = width;
            auto launch_ch = [&]() {
                void* args[] = {&dX, &rows_l, &width_l, &dY};
                unsigned grid = static_cast<unsigned>(rows > 65535ULL ? 65535ULL : rows);
                jit.launch(kch, dim3(grid), dim3(ch.block_size), args);
            };
            auto launch_df = [&]() {
                void* args[] = {&dX, &rows_l, &width_l, &dY};
                unsigned grid = static_cast<unsigned>(rows > 65535ULL ? 65535ULL : rows);
                jit.launch(kdf, dim3(grid), dim3(df.block_size), args);
            };
            double sel_ms = 0;
            double def_ms = 0;
            {
                std::vector<float> ss;
                std::vector<float> dd;
                cudaEvent_t ev0;
                cudaEvent_t ev1;
                CUDA_CHECK(cudaEventCreate(&ev0));
                CUDA_CHECK(cudaEventCreate(&ev1));
                for (int i = 0; i < 2; ++i) {
                    launch_df();
                    launch_ch();
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int i = 0; i < 7; ++i) {
                    float ms = 0.f;
                    CUDA_CHECK(cudaEventRecord(ev0));
                    launch_df();
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    dd.push_back(ms);
                    CUDA_CHECK(cudaEventRecord(ev0));
                    launch_ch();
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    ss.push_back(ms);
                }
                CUDA_CHECK(cudaEventDestroy(ev0));
                CUDA_CHECK(cudaEventDestroy(ev1));
                std::sort(ss.begin(), ss.end());
                std::sort(dd.begin(), dd.end());
                sel_ms = ss[ss.size() / 2];
                def_ms = dd[dd.size() / 2];
            }
            double speedup = (sel_ms > 0.0) ? (def_ms / sel_ms) : 0.0;
            if (sh) {
                bjson << ",\n";
            }
            bjson << "    {\"rows\": " << rows << ", \"width\": " << width << ", \"bit_exact\": " << tf(exact)
                  << ", \"specials_bit_exact\": " << tf(specials) << ", \"arms_tested\": " << arms_tested
                  << ", \"mismatches\": " << mismatches << ", \"default_arm\": {\"block\": " << df.block_size
                  << ", \"items\": " << df.items_per_thread << ", \"stage\": " << df.stage_strategy
                  << "}, \"default_ms\": ";
            json_num(bjson, def_ms);
            bjson << ", \"selected_arm\": {\"block\": " << ch.block_size << ", \"items\": " << ch.items_per_thread
                  << ", \"stage\": " << ch.stage_strategy << "}, \"selected_ms\": ";
            json_num(bjson, sel_ms);
            bjson << ", \"speedup_vs_default\": ";
            json_num(bjson, speedup);
            bjson << ", \"trajectory\": " << traj.str() << "}";
            std::printf("bandit rows=%llu width=%llu exact=%d mis=%lld selected=(%d,%d,%d) speedup=%.3f\n",
                        rows, width, (int)exact, mismatches, ch.block_size, ch.items_per_thread, ch.stage_strategy, speedup);
        }
        bjson << "\n  ]";

        // ----- CUB gpu_to_gpu vs ReproAcc -----
        const unsigned long long ns[] = {100000ULL, 1000000ULL, 10000000ULL};
        const char* dists[] = {"uniform", "adversarial_cancellation"};
        double* d_in = dX;
        double* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, sizeof(double)));
        const auto& krepro = jit.repro_rows(256, 8, 1, FetchMode::PreferCache);
        auto env = cuda::execution::require(cuda::execution::determinism::gpu_to_gpu);

        std::ostringstream cjson;
        cjson << "[\n";
        bool cub_section_ok = true;
        int cub_i = 0;
        for (unsigned long long n : ns) {
            for (int di = 0; di < 2; ++di) {
                std::vector<double> hx(static_cast<std::size_t>(n));
                if (di == 0) {
                    std::mt19937 rngu(42u + static_cast<unsigned>(n));
                    std::uniform_real_distribution<double> ud(-1.0, 1.0);
                    for (std::size_t i = 0; i < hx.size(); ++i) {
                        hx[i] = ud(rngu);
                    }
                } else {
                    std::size_t i = 0;
                    for (int e = -500; e <= 500 && i + 1 < hx.size(); ++e) {
                        hx[i++] = std::ldexp(1.0, e);
                        hx[i++] = -std::ldexp(1.0, e);
                    }
                    const double cycle[4] = {1e16, 1.0, -1e16, 2.0};
                    std::size_t c = 0;
                    for (; i < hx.size(); ++i) {
                        hx[i] = cycle[c & 3u];
                        ++c;
                    }
                }
                double ref = cpu_repro_sum(hx.data(), hx.size());
                std::vector<double> rev(hx.rbegin(), hx.rend());
                std::vector<double> perm = hx;
                std::mt19937 rngp(99u);
                std::shuffle(perm.begin(), perm.end(), rngp);

                auto run_repro = [&](const std::vector<double>& v) {
                    CUDA_CHECK(cudaMemcpy(d_in, v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice));
                    unsigned long long rows = 1;
                    unsigned long long width = v.size();
                    void* args[] = {&d_in, &rows, &width, &d_out};
                    jit.launch(krepro, dim3(1), dim3(256), args);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    double got = 0;
                    CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(double), cudaMemcpyDeviceToHost));
                    return got;
                };
                auto run_cub = [&](const std::vector<double>& v) {
                    CUDA_CHECK(cudaMemcpy(d_in, v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice));
                    cudaError_t st = cub::DeviceReduce::Sum(d_in, d_out, static_cast<int>(v.size()), env);
                    if (st != cudaSuccess) {
                        std::fprintf(stderr, "CUB Sum failed: %s\n", cudaGetErrorString(st));
                        std::exit(1);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    double got = 0;
                    CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(double), cudaMemcpyDeviceToHost));
                    return got;
                };
                double r_fwd = run_repro(hx);
                double r_rev = run_repro(rev);
                double r_perm = run_repro(perm);
                double c_fwd = run_cub(hx);
                double c_rev = run_cub(rev);
                double c_perm = run_cub(perm);
                auto time_repro = [&]() {
                    unsigned long long rows = 1;
                    unsigned long long width = n;
                    void* args[] = {&d_in, &rows, &width, &d_out};
                    jit.launch(krepro, dim3(1), dim3(256), args);
                };
                auto time_cub = [&]() {
                    cudaError_t st = cub::DeviceReduce::Sum(d_in, d_out, static_cast<int>(n), env);
                    if (st != cudaSuccess) {
                        std::fprintf(stderr, "CUB Sum timing failed: %s\n", cudaGetErrorString(st));
                        std::exit(1);
                    }
                };
                CUDA_CHECK(cudaMemcpy(d_in, hx.data(), hx.size() * sizeof(double), cudaMemcpyHostToDevice));
                double repro_ms = 0;
                double cub_ms = 0;
                {
                    std::vector<float> rs;
                    std::vector<float> cs;
                    cudaEvent_t ev0;
                    cudaEvent_t ev1;
                    CUDA_CHECK(cudaEventCreate(&ev0));
                    CUDA_CHECK(cudaEventCreate(&ev1));
                    for (int w = 0; w < 2; ++w) {
                        time_cub();
                        time_repro();
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    for (int i = 0; i < 5; ++i) {
                        float ms = 0.f;
                        CUDA_CHECK(cudaEventRecord(ev0));
                        time_cub();
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        cs.push_back(ms);
                        CUDA_CHECK(cudaEventRecord(ev0));
                        time_repro();
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        rs.push_back(ms);
                    }
                    CUDA_CHECK(cudaEventDestroy(ev0));
                    CUDA_CHECK(cudaEventDestroy(ev1));
                    std::sort(rs.begin(), rs.end());
                    std::sort(cs.begin(), cs.end());
                    repro_ms = rs[rs.size() / 2];
                    cub_ms = cs[cs.size() / 2];
                }
                bool repro_inv = f64_to_bits(r_fwd) == f64_to_bits(r_rev) && f64_to_bits(r_fwd) == f64_to_bits(r_perm) &&
                                 f64_to_bits(r_fwd) == f64_to_bits(ref);
                bool cub_inv = f64_to_bits(c_fwd) == f64_to_bits(c_rev) && f64_to_bits(c_fwd) == f64_to_bits(c_perm);
                if (!repro_inv) {
                    cub_section_ok = false;
                    std::fprintf(stderr, "repro not exact/invariant n=%llu dist=%s ref %s fwd %s\n", n, dists[di],
                                 hex_u64(f64_to_bits(ref)).c_str(), hex_u64(f64_to_bits(r_fwd)).c_str());
                }
                if (cub_i) {
                    cjson << ",\n";
                }
                ++cub_i;
                cjson << "    {\"n\": " << n << ", \"distribution\": \"" << dists[di] << "\", \"repro_ms\": ";
                json_num(cjson, repro_ms);
                cjson << ", \"cub_gpu_to_gpu_ms\": ";
                json_num(cjson, cub_ms);
                cjson << ", \"repro_max_abs_err\": ";
                json_num(cjson, abs_err(r_fwd, ref));
                cjson << ", \"repro_ulp_err\": " << ulp_distance(r_fwd, ref);
                cjson << ", \"cub_max_abs_err\": ";
                json_num(cjson, abs_err(c_fwd, ref));
                cjson << ", \"cub_ulp_err\": " << ulp_distance(c_fwd, ref);
                cjson << ", \"repro_order_invariant\": " << tf(repro_inv);
                cjson << ", \"cub_order_invariant\": " << tf(cub_inv);
                cjson << ", \"reference_bits\": \"" << hex_u64(f64_to_bits(ref)) << "\"";
                cjson << ", \"repro_forward_bits\": \"" << hex_u64(f64_to_bits(r_fwd)) << "\"";
                cjson << ", \"repro_reversed_bits\": \"" << hex_u64(f64_to_bits(r_rev)) << "\"";
                cjson << ", \"repro_permuted_bits\": \"" << hex_u64(f64_to_bits(r_perm)) << "\"";
                cjson << ", \"cub_forward_bits\": \"" << hex_u64(f64_to_bits(c_fwd)) << "\"";
                cjson << ", \"cub_reversed_bits\": \"" << hex_u64(f64_to_bits(c_rev)) << "\"";
                cjson << ", \"cub_permuted_bits\": \"" << hex_u64(f64_to_bits(c_perm)) << "\"";
                cjson << ", \"cub_api\": \"cub::DeviceReduce::Sum(d_in, d_out, n, cuda::execution::require(cuda::execution::determinism::gpu_to_gpu))\"";
                cjson << ", \"repro_arm\": {\"block\": 256, \"items\": 8, \"stage\": 1}}";
                std::printf("cub n=%llu %s repro_ulp=%lld cub_ulp=%lld cub_inv=%d repro_ms=%.4f cub_ms=%.4f\n",
                            n, dists[di], ulp_distance(r_fwd, ref), ulp_distance(c_fwd, ref), (int)cub_inv, repro_ms, cub_ms);
            }
        }
        cjson << "\n  ]";
        cudaFree(dX);
        cudaFree(dY);
        cudaFree(d_out);

        std::ofstream out(out_path);
        if (!out) {
            std::fprintf(stderr, "cannot write %s\n", out_path);
            return 1;
        }
        out << "{\n";
        out << "  \"benchmark\": \"gpu_nvrtc_cub_rtx5070\",\n";
        out << "  \"device\": \"" << prop.name << "\",\n";
        out << "  \"sm\": \"sm_" << prop.major << prop.minor << "\",\n";
        out << "  \"cuda_runtime\": " << jit.runtime_version() << ",\n";
        out << "  \"fmad\": false,\n";
        out << "  \"q112_bit_exact\": " << tf(all_exact) << ",\n";
        out << "  \"repro_bit_exact\": " << tf(bandit_exact) << ",\n";
        out << "  \"q112\": " << qjson.str() << ",\n";
        out << "  \"bandit\": " << bjson.str() << ",\n";
        out << "  \"cub_vs_repro\": " << cjson.str() << "\n";
        out << "}\n";
        out.close();
        std::printf("wrote %s q112_exact=%d repro_exact=%d\n", out_path, (int)all_exact, (int)bandit_exact);
        if (!all_exact || !bandit_exact || !cub_section_ok) {
            return 1;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}

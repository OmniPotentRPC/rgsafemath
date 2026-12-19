// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Runtime NVRTC specializer for Q16.112 panel quantize, Q16.112 CRT epilogue,
// and order-invariant 67-limb ReproAcc row sums. Constants are baked into PTX
// immediates. A two-level PTX cache (process map + on-disk) and an online
// GPU Bayesian linear bandit sit next to the launcher.
//
// Host math (tables, emitters, bandit) compiles without CUDA when
// RGSM_NVRTC_JIT_NO_CUDA is defined. The loader needs nvrtc + the CUDA driver.

#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <cstdlib>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef RGSM_NVRTC_JIT_NO_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>
#endif

namespace rgsm {
namespace nvrtc_jit {

inline constexpr int kMaxModuli = 24;
inline constexpr int kScaleNonFinite = (-2147483647 - 1);
inline constexpr int kReproLimbs = 67;
inline constexpr int kReproMinExp = -1074;
inline constexpr int kNormalizeInterval = 4096;
inline constexpr unsigned long long kCanonicalNanBits = 0x7ff8000000000000ULL;

inline constexpr unsigned kFlagNan = 1u << 0;
inline constexpr unsigned kFlagPosInf = 1u << 1;
inline constexpr unsigned kFlagNegInf = 1u << 2;
inline constexpr unsigned kFlagPosOrNonzero = 1u << 3;
inline constexpr unsigned kFlagNegZero = 1u << 4;

// Pairwise-coprime prime powers <= 256. Index 0 is 256 (byte mask / Barrett).
inline constexpr int kModuliHost[kMaxModuli] = {
    256, 243, 251, 241, 239, 233, 229, 227, 223, 211, 199, 197,
    193, 191, 181, 179, 173, 169, 167, 163, 157, 151, 149, 139};

struct DD {
    double hi;
    double lo;
};

inline double dd_add_rn(double a, double b) { return a + b; }

inline DD two_sum(double a, double b) {
    double s = dd_add_rn(a, b);
    double bb = dd_add_rn(s, -a);
    double e = dd_add_rn(dd_add_rn(a, -dd_add_rn(s, -bb)), dd_add_rn(b, -bb));
    return DD{s, e};
}

inline DD fast_two_sum(double a, double b) {
    double s = dd_add_rn(a, b);
    double e = dd_add_rn(b, -dd_add_rn(s, -a));
    return DD{s, e};
}

inline DD two_prod(double a, double b) {
    double p = a * b;
    double e = std::fma(a, b, -p);
    return DD{p, e};
}

inline DD dd_add(DD a, DD b) {
    DD s = two_sum(a.hi, b.hi);
    DD t = two_sum(a.lo, b.lo);
    s.lo = dd_add_rn(s.lo, t.hi);
    s = fast_two_sum(s.hi, s.lo);
    s.lo = dd_add_rn(s.lo, t.lo);
    return fast_two_sum(s.hi, s.lo);
}

inline DD dd_mul(DD a, DD b) {
    DD p = two_prod(a.hi, b.hi);
    p.lo = std::fma(a.hi, b.lo, std::fma(a.lo, b.hi, p.lo));
    return fast_two_sum(p.hi, p.lo);
}

struct Q112Tables {
    int s;
    int m[kMaxModuli];
    int half_m[kMaxModuli];
    long long barrett39[kMaxModuli];
    unsigned long long inv64[kMaxModuli];
    unsigned long long omega_hi[kMaxModuli];
    unsigned long long omega_lo[kMaxModuli];
    double p_hi;
    double p_lo;
    double log2_p;
};

inline int mod_inv_i32(int a, int m) {
    int t = 0;
    int newt = 1;
    int r = m;
    int newr = a % m;
    if (newr < 0) {
        newr += m;
    }
    while (newr != 0) {
        int q = r / newr;
        int tmp = t - q * newt;
        t = newt;
        newt = tmp;
        tmp = r - q * newr;
        r = newr;
        newr = tmp;
    }
    if (t < 0) {
        t += m;
    }
    return t;
}

inline Q112Tables build_q112_tables(int s) {
    if (s < 1 || s > kMaxModuli) {
        throw std::runtime_error("Q16.112 modulus count out of range");
    }
    Q112Tables t{};
    t.s = s;
    DD p{1.0, 0.0};
    double log2_p = 0.0;
    for (int r = 0; r < s; ++r) {
        int mr = kModuliHost[r];
        t.m[r] = mr;
        t.half_m[r] = mr >> 1;
        t.barrett39[r] = static_cast<long long>(((1ULL << 39) / static_cast<unsigned long long>(mr)) + 1ULL);
        t.inv64[r] = static_cast<unsigned long long>(
            (static_cast<unsigned __int128>(1) << 64) / static_cast<unsigned long long>(mr));
        p = dd_mul(p, DD{static_cast<double>(mr), 0.0});
        log2_p += std::log2(static_cast<double>(mr));
    }
    t.p_hi = p.hi;
    t.p_lo = p.lo;
    t.log2_p = log2_p;
    for (int r = 0; r < s; ++r) {
        int mr = t.m[r];
        int mr_mod = 1;
        for (int j = 0; j < s; ++j) {
            if (j != r) {
                mr_mod = (mr_mod * (t.m[j] % mr)) % mr;
            }
        }
        int wr = mod_inv_i32(mr_mod, mr);
        unsigned __int128 num_hi = static_cast<unsigned __int128>(wr) << 48;
        unsigned __int128 q_hi = num_hi / static_cast<unsigned __int128>(mr);
        unsigned __int128 rem_hi = num_hi % static_cast<unsigned __int128>(mr);
        unsigned __int128 num_lo = (rem_hi << 64) + static_cast<unsigned __int128>(mr / 2);
        unsigned __int128 q_lo = num_lo / static_cast<unsigned __int128>(mr);
        if (q_lo >= (static_cast<unsigned __int128>(1) << 64)) {
            q_lo -= (static_cast<unsigned __int128>(1) << 64);
            q_hi += 1;
        }
        t.omega_hi[r] = static_cast<unsigned long long>(q_hi);
        t.omega_lo[r] = static_cast<unsigned long long>(q_lo);
    }
    return t;
}

// Exact centered residue in (-m/2, m/2], with the m=256 tie 128 mapped to -128.
inline int ref_centered(int x, int m) {
    long long r = static_cast<long long>(x) % static_cast<long long>(m);
    if (r < 0) {
        r += m;
    }
    int half = m >> 1;
    if (r > half) {
        r -= m;
    }
    if (m == 256 && r == 128) {
        r = -128;
    }
    return static_cast<int>(r);
}

// Barrett39 signed reduction. Same arithmetic the JIT and AOT kernels emit.
inline int barrett39_centered(int x, int m, int half_m, long long barrett39) {
    long long q = (static_cast<long long>(x) * barrett39) >> 39;
    int q32 = static_cast<int>(q);
    int r = static_cast<int>(static_cast<long long>(x) - static_cast<long long>(q32) * static_cast<long long>(m));
    if (r > half_m) {
        r -= m;
    }
    if (r > half_m) {
        r -= m;
    }
    if (r < -half_m) {
        r += m;
    }
    if (r < -half_m) {
        r += m;
    }
    if (m == 256 && r == 128) {
        r = -128;
    }
    return r;
}

inline unsigned barrett64_mod(unsigned long long u, unsigned m, unsigned long long inv);

inline unsigned pow2_mod_u(int e, unsigned m) {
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

// Same steps the quantize kernel emits, including the m=256 tie.
inline void host_quantize_residues(double x, int alpha, const Q112Tables& t, int* out) {
    unsigned long long bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    int sign = static_cast<int>(bits >> 63);
    int exp_raw = static_cast<int>((bits >> 52) & 0x7ffULL);
    unsigned long long frac = bits & 0x000fffffffffffffULL;
    if ((exp_raw == 0 && frac == 0ULL) || exp_raw == 0x7ff || alpha == kScaleNonFinite) {
        for (int r = 0; r < t.s; ++r) {
            out[r] = 0;
        }
        return;
    }
    unsigned long long mant = (exp_raw == 0) ? frac : (frac | (1ULL << 52));
    int e = (exp_raw == 0) ? -1074 : (exp_raw - 1075);
    int sh = e + alpha;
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
        for (int r = 0; r < t.s; ++r) {
            unsigned m = static_cast<unsigned>(t.m[r]);
            int rem = static_cast<int>(barrett64_mod(u, m, t.inv64[r]));
            if (sign && rem != 0) {
                rem = static_cast<int>(m) - rem;
            }
            if (m == 256u) {
                if (rem >= 128) {
                    rem -= 256;
                }
            } else {
                if (rem > t.half_m[r]) {
                    rem -= static_cast<int>(m);
                }
                if (rem < -t.half_m[r]) {
                    rem += static_cast<int>(m);
                }
            }
            out[r] = rem;
        }
    } else {
        for (int r = 0; r < t.s; ++r) {
            unsigned m = static_cast<unsigned>(t.m[r]);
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
                unsigned m_rem = barrett64_mod(mant, m, t.inv64[r]);
                unsigned p2 = pow2_mod_u(sh, m);
                rem = static_cast<int>((m_rem * p2) % m);
                if (sign) {
                    rem = -rem;
                }
                if (rem > t.half_m[r]) {
                    rem -= static_cast<int>(m);
                }
                if (rem < -t.half_m[r]) {
                    rem += static_cast<int>(m);
                }
            }
            out[r] = rem;
        }
    }
}

// Production AOT quantize (rgsafemath_ozaki2_v2_gpu.cu), used as an independent check.
inline void ref_quantize_residues(double x, int alpha, const Q112Tables& t, int* out) {
    unsigned long long bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    int sign = static_cast<int>(bits >> 63);
    int exp_raw = static_cast<int>((bits >> 52) & 0x7ffULL);
    unsigned long long frac = bits & 0x000fffffffffffffULL;
    if ((exp_raw == 0 && frac == 0ULL) || exp_raw == 0x7ff || alpha == kScaleNonFinite) {
        for (int r = 0; r < t.s; ++r) {
            out[r] = 0;
        }
        return;
    }
    unsigned long long mant = (exp_raw == 0) ? frac : (frac | (1ULL << 52));
    int e = (exp_raw == 0) ? -1074 : (exp_raw - 1075);
    int sh = e + alpha;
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
        int r0 = static_cast<int>(u & 255ULL);
        if (sign && r0 != 0) {
            r0 = 256 - r0;
        }
        if (r0 >= 128) {
            r0 -= 256;
        }
        out[0] = r0;
        for (int r = 1; r < t.s; ++r) {
            unsigned m = static_cast<unsigned>(t.m[r]);
            int rem = static_cast<int>(barrett64_mod(u, m, t.inv64[r]));
            if (sign) {
                rem = -rem;
            }
            if (rem > t.half_m[r]) {
                rem -= t.m[r];
            }
            if (rem < -t.half_m[r]) {
                rem += t.m[r];
            }
            out[r] = rem;
        }
    } else {
        int r0 = (sh >= 8) ? 0 : static_cast<int>((mant << sh) & 255ULL);
        if (sign && r0 != 0) {
            r0 = 256 - r0;
        }
        if (r0 >= 128) {
            r0 -= 256;
        }
        out[0] = r0;
        for (int r = 1; r < t.s; ++r) {
            unsigned m = static_cast<unsigned>(t.m[r]);
            unsigned m_rem = barrett64_mod(mant, m, t.inv64[r]);
            unsigned p2 = pow2_mod_u(sh, m);
            int rem = static_cast<int>((m_rem * p2) % m);
            if (sign) {
                rem = -rem;
            }
            if (rem > t.half_m[r]) {
                rem -= t.m[r];
            }
            if (rem < -t.half_m[r]) {
                rem += t.m[r];
            }
            out[r] = rem;
        }
    }
}

inline unsigned barrett64_mod(unsigned long long u, unsigned m, unsigned long long inv) {
    unsigned __int128 prod = static_cast<unsigned __int128>(u) * inv;
    unsigned long long q = static_cast<unsigned long long>(prod >> 64);
    unsigned long long rem = u - q * static_cast<unsigned long long>(m);
    if (rem >= m) {
        rem -= m;
    }
    if (rem >= m) {
        rem -= m;
    }
    return static_cast<unsigned>(rem);
}

inline std::string hex_ull(unsigned long long v) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "0x%llxULL", v);
    return std::string(buf);
}

inline std::string hex_f64(double x) {
    unsigned long long u = 0;
    std::memcpy(&u, &x, sizeof(u));
    char buf[80];
    std::snprintf(buf, sizeof(buf), "__longlong_as_double(0x%llxLL)", u);
    return std::string(buf);
}

inline void replace_all(std::string& s, const std::string& from, const std::string& to) {
    if (from.empty()) {
        return;
    }
    std::string out;
    out.reserve(s.size());
    std::size_t pos = 0;
    while (pos < s.size()) {
        std::size_t found = s.find(from, pos);
        if (found == std::string::npos) {
            out.append(s, pos, std::string::npos);
            break;
        }
        out.append(s, pos, found - pos);
        out += to;
        pos = found + from.size();
    }
    s.swap(out);
}

inline unsigned long long fnv1a64(const std::string& s) {
    unsigned long long h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<unsigned long long>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::string emit_q112_quantize_source(const Q112Tables& t, int block_x, int block_y) {
    if (block_x < 1 || block_y < 1) {
        throw std::runtime_error("quantize block dims must be positive");
    }
    std::ostringstream o;
    o << "extern \"C\" {\n\n";
    o << "__device__ __forceinline__ unsigned rgsm_u64_mod(unsigned long long u, unsigned m, unsigned long long inv) {\n";
    o << "    unsigned long long q = __umul64hi(u, inv);\n";
    o << "    unsigned long long rem = u - q * (unsigned long long)m;\n";
    o << "    if (rem >= m) rem -= m;\n";
    o << "    if (rem >= m) rem -= m;\n";
    o << "    return (unsigned)rem;\n";
    o << "}\n\n";
    o << "__device__ __forceinline__ unsigned rgsm_pow2_mod(int e, unsigned m) {\n";
    o << "    unsigned res = 1u;\n";
    o << "    unsigned base = 2u % m;\n";
    o << "    while (e > 0) {\n";
    o << "        if (e & 1) res = (res * base) % m;\n";
    o << "        base = (base * base) % m;\n";
    o << "        e >>= 1;\n";
    o << "    }\n";
    o << "    return res;\n";
    o << "}\n\n";
    o << "__global__ void rgsm_jit_q112_quantize(\n";
    o << "    const double* __restrict__ A,\n";
    o << "    const int* __restrict__ alpha,\n";
    o << "    int rows,\n";
    o << "    int cols,\n";
    o << "    signed char* __restrict__ out) {\n";
    o << "    constexpr int BX = " << block_x << ";\n";
    o << "    constexpr int BY = " << block_y << ";\n";
    o << "    constexpr int S = " << t.s << ";\n";
    o << "    constexpr int kNonFinite = -2147483647 - 1;\n";
    o << "    int col = (int)blockIdx.x * BX + (int)threadIdx.x;\n";
    o << "    int row = (int)blockIdx.y * BY + (int)threadIdx.y;\n";
    o << "    if (threadIdx.x >= (unsigned)BX || threadIdx.y >= (unsigned)BY) return;\n";
    o << "    if (row >= rows || col >= cols) return;\n";
    o << "    unsigned long long stride = (unsigned long long)rows * (unsigned long long)cols;\n";
    o << "    unsigned long long idx = (unsigned long long)row * (unsigned long long)cols + (unsigned long long)col;\n";
    o << "    double x = A[idx];\n";
    o << "    int a = alpha[row];\n";
    o << "    unsigned long long bits = (unsigned long long)__double_as_longlong(x);\n";
    o << "    int sign = (int)(bits >> 63);\n";
    o << "    int exp_raw = (int)((bits >> 52) & 0x7ffULL);\n";
    o << "    unsigned long long frac = bits & 0x000fffffffffffffULL;\n";
    o << "    if ((exp_raw == 0 && frac == 0ULL) || exp_raw == 0x7ff || a == kNonFinite) {\n";
    for (int r = 0; r < t.s; ++r) {
        o << "        out[(unsigned long long)" << r << " * stride + idx] = 0;\n";
    }
    o << "        return;\n";
    o << "    }\n";
    o << "    unsigned long long mant = (exp_raw == 0) ? frac : (frac | (1ULL << 52));\n";
    o << "    int e = (exp_raw == 0) ? -1074 : (exp_raw - 1075);\n";
    o << "    int sh = e + a;\n";
    o << "    if (sh < 0) {\n";
    o << "        int rsh = -sh;\n";
    o << "        unsigned long long u = 0ULL;\n";
    o << "        if (rsh <= 53) {\n";
    o << "            unsigned long long qv = (rsh < 64) ? (mant >> rsh) : 0ULL;\n";
    o << "            unsigned long long half_bit = 1ULL << (rsh - 1);\n";
    o << "            unsigned long long remb = mant & ((1ULL << rsh) - 1ULL);\n";
    o << "            if (remb > half_bit || (remb == half_bit && (qv & 1ULL))) qv += 1ULL;\n";
    o << "            u = qv;\n";
    o << "        }\n";
    for (int r = 0; r < t.s; ++r) {
        o << "        {\n";
        o << "            constexpr unsigned m = " << t.m[r] << "u;\n";
        o << "            constexpr unsigned long long inv = " << hex_ull(t.inv64[r]) << ";\n";
        o << "            constexpr int half_m = " << t.half_m[r] << ";\n";
        o << "            unsigned urem = rgsm_u64_mod(u, m, inv);\n";
        o << "            int rem = (int)urem;\n";
        o << "            if (sign && rem != 0) rem = (int)m - rem;\n";
        if (t.m[r] == 256) {
            o << "            if (rem >= 128) rem -= 256;\n";
        } else {
            o << "            if (rem > half_m) rem -= (int)m;\n";
            o << "            if (rem < -half_m) rem += (int)m;\n";
        }
        o << "            out[(unsigned long long)" << r << " * stride + idx] = (signed char)rem;\n";
        o << "        }\n";
    }
    o << "    } else {\n";
    for (int r = 0; r < t.s; ++r) {
        o << "        {\n";
        o << "            constexpr unsigned m = " << t.m[r] << "u;\n";
        o << "            constexpr unsigned long long inv = " << hex_ull(t.inv64[r]) << ";\n";
        o << "            constexpr int half_m = " << t.half_m[r] << ";\n";
        o << "            int rem;\n";
        if (t.m[r] == 256) {
            o << "            rem = (sh >= 8) ? 0 : (int)((mant << sh) & 255ULL);\n";
            o << "            if (sign && rem != 0) rem = 256 - rem;\n";
            o << "            if (rem >= 128) rem -= 256;\n";
            o << "            (void)inv;\n";
            o << "            (void)half_m;\n";
        } else {
            o << "            unsigned m_rem = rgsm_u64_mod(mant, m, inv);\n";
            o << "            unsigned p2 = rgsm_pow2_mod(sh, m);\n";
            o << "            rem = (int)((m_rem * p2) % m);\n";
            o << "            if (sign) rem = -rem;\n";
            o << "            if (rem > half_m) rem -= (int)m;\n";
            o << "            if (rem < -half_m) rem += (int)m;\n";
        }
        o << "            out[(unsigned long long)" << r << " * stride + idx] = (signed char)rem;\n";
        o << "        }\n";
    }
    o << "    }\n";
    o << "    (void)S;\n";
    o << "}\n\n";
    o << "}\n";
    return o.str();
}

inline std::string emit_crt_residue_block(const Q112Tables& t, int r) {
    std::ostringstream o;
    o << "    {\n";
    o << "        constexpr int m = " << t.m[r] << ";\n";
    o << "        constexpr int half_m = " << t.half_m[r] << ";\n";
    o << "        constexpr long long barrett39 = " << t.barrett39[r] << "LL;\n";
    o << "        constexpr unsigned long long o_lo = " << hex_ull(t.omega_lo[r]) << ";\n";
    o << "        constexpr unsigned long long o_hi = " << hex_ull(t.omega_hi[r]) << ";\n";
    o << "        int c_raw = C_mod[(unsigned long long)" << r << " * tot + idx];\n";
    o << "        long long q = ((long long)c_raw * barrett39) >> 39;\n";
    o << "        int c_hat = (int)((long long)c_raw - (long long)(int)q * (long long)m);\n";
    o << "        if (c_hat > half_m) c_hat -= m;\n";
    o << "        if (c_hat > half_m) c_hat -= m;\n";
    o << "        if (c_hat < -half_m) c_hat += m;\n";
    o << "        if (c_hat < -half_m) c_hat += m;\n";
    if (t.m[r] == 256) {
        o << "        if (c_hat == 128) c_hat = -128;\n";
    }
    o << "        int mag = (c_hat < 0) ? -c_hat : c_hat;\n";
    o << "        unsigned long long u_lo = o_lo * (unsigned long long)mag;\n";
    o << "        unsigned long long u_hi = o_hi * (unsigned long long)mag + __umul64hi(o_lo, (unsigned long long)mag);\n";
    o << "        if (c_hat >= 0) {\n";
    o << "            unsigned long long old_lo = acc_lo;\n";
    o << "            acc_lo += u_lo;\n";
    o << "            acc_hi += (long long)u_hi + (acc_lo < old_lo ? 1LL : 0LL);\n";
    o << "        } else {\n";
    o << "            unsigned long long old_lo = acc_lo;\n";
    o << "            acc_lo -= u_lo;\n";
    o << "            acc_hi -= (long long)u_hi + (old_lo < u_lo ? 1LL : 0LL);\n";
    o << "        }\n";
    o << "    }\n";
    return o.str();
}

inline std::string emit_q112_crt_source(const Q112Tables& t, int block_x, int block_y) {
    std::ostringstream o;
    o << "extern \"C\" {\n\n";
    o << "__device__ __forceinline__ double rgsm_dadd(double a, double b) { return __dadd_rn(a, b); }\n";
    o << "__device__ __forceinline__ double rgsm_dmul(double a, double b) { return __dmul_rn(a, b); }\n";
    o << "__device__ __forceinline__ double rgsm_dfma(double a, double b, double c) { return __fma_rn(a, b, c); }\n";
    o << "struct RgsmDD { double hi; double lo; };\n";
    o << "__device__ __forceinline__ RgsmDD rgsm_two_sum(double a, double b) {\n";
    o << "    double s = rgsm_dadd(a, b);\n";
    o << "    double bb = rgsm_dadd(s, -a);\n";
    o << "    double e = rgsm_dadd(rgsm_dadd(a, -rgsm_dadd(s, -bb)), rgsm_dadd(b, -bb));\n";
    o << "    RgsmDD d; d.hi = s; d.lo = e; return d;\n";
    o << "}\n";
    o << "__device__ __forceinline__ RgsmDD rgsm_fast_two_sum(double a, double b) {\n";
    o << "    double s = rgsm_dadd(a, b);\n";
    o << "    double e = rgsm_dadd(b, -rgsm_dadd(s, -a));\n";
    o << "    RgsmDD d; d.hi = s; d.lo = e; return d;\n";
    o << "}\n";
    o << "__device__ __forceinline__ RgsmDD rgsm_two_prod(double a, double b) {\n";
    o << "    double p = rgsm_dmul(a, b);\n";
    o << "    double e = rgsm_dfma(a, b, -p);\n";
    o << "    RgsmDD d; d.hi = p; d.lo = e; return d;\n";
    o << "}\n";
    o << "__device__ __forceinline__ RgsmDD rgsm_dd_add(RgsmDD a, RgsmDD b) {\n";
    o << "    RgsmDD s = rgsm_two_sum(a.hi, b.hi);\n";
    o << "    RgsmDD t = rgsm_two_sum(a.lo, b.lo);\n";
    o << "    s.lo = rgsm_dadd(s.lo, t.hi);\n";
    o << "    s = rgsm_fast_two_sum(s.hi, s.lo);\n";
    o << "    s.lo = rgsm_dadd(s.lo, t.lo);\n";
    o << "    return rgsm_fast_two_sum(s.hi, s.lo);\n";
    o << "}\n";
    o << "__device__ __forceinline__ RgsmDD rgsm_dd_mul(RgsmDD a, RgsmDD b) {\n";
    o << "    RgsmDD p = rgsm_two_prod(a.hi, b.hi);\n";
    o << "    p.lo = rgsm_dfma(a.hi, b.lo, rgsm_dfma(a.lo, b.hi, p.lo));\n";
    o << "    return rgsm_fast_two_sum(p.hi, p.lo);\n";
    o << "}\n\n";
    o << "__global__ void rgsm_jit_q112_crt_epilogue(\n";
    o << "    const int* __restrict__ C_mod,\n";
    o << "    const int* __restrict__ alpha,\n";
    o << "    const int* __restrict__ beta,\n";
    o << "    int M,\n";
    o << "    int N,\n";
    o << "    int K,\n";
    o << "    const double* __restrict__ A_orig,\n";
    o << "    const double* __restrict__ B_orig,\n";
    o << "    double* __restrict__ C_hi) {\n";
    o << "    constexpr int BX = " << block_x << ";\n";
    o << "    constexpr int BY = " << block_y << ";\n";
    o << "    constexpr int S = " << t.s << ";\n";
    o << "    constexpr int kNonFinite = -2147483647 - 1;\n";
    unsigned long long p_hi_bits = 0;
    unsigned long long p_lo_bits = 0;
    std::memcpy(&p_hi_bits, &t.p_hi, sizeof(p_hi_bits));
    std::memcpy(&p_lo_bits, &t.p_lo, sizeof(p_lo_bits));
    o << "    double P_hi;\n";
    o << "    double P_lo;\n";
    o << "    asm volatile(\"mov.b64 %0, 0x" << std::hex << p_hi_bits << std::dec << ";\" : \"=d\"(P_hi));\n";
    o << "    asm volatile(\"mov.b64 %0, 0x" << std::hex << p_lo_bits << std::dec << ";\" : \"=d\"(P_lo));\n";
    o << "    int col = (int)blockIdx.x * BX + (int)threadIdx.x;\n";
    o << "    int row = (int)blockIdx.y * BY + (int)threadIdx.y;\n";
    o << "    if (threadIdx.x >= (unsigned)BX || threadIdx.y >= (unsigned)BY) return;\n";
    o << "    if (row >= M || col >= N) return;\n";
    o << "    unsigned long long tot = (unsigned long long)M * (unsigned long long)N;\n";
    o << "    unsigned long long idx = (unsigned long long)row * (unsigned long long)N + (unsigned long long)col;\n";
    o << "    int a_sh = alpha[row];\n";
    o << "    int b_sh = beta[col];\n";
    o << "    if (a_sh == kNonFinite || b_sh == kNonFinite) {\n";
    o << "        double acc = __longlong_as_double(0x7ff8000000000000LL);\n";
    o << "        if (A_orig && B_orig) {\n";
    o << "            acc = 0.0;\n";
    o << "            const double* rp = A_orig + (unsigned long long)row * (unsigned long long)K;\n";
    o << "            for (int k = 0; k < K; ++k) {\n";
    o << "                acc = rgsm_dadd(acc, rgsm_dmul(rp[k], B_orig[(unsigned long long)k * (unsigned long long)N + (unsigned long long)col]));\n";
    o << "            }\n";
    o << "        }\n";
    o << "        C_hi[idx] = acc;\n";
    o << "        return;\n";
    o << "    }\n";
    o << "    long long acc_hi = 0;\n";
    o << "    unsigned long long acc_lo = 0ULL;\n";
    for (int r = 0; r < t.s; ++r) {
        o << emit_crt_residue_block(t, r);
    }
    o << "    long long frac_hi = (acc_hi << 16) >> 16;\n";
    o << "    int shift = -(a_sh + b_sh);\n";
    o << "    if (frac_hi == 0 && acc_lo == 0ULL) {\n";
    o << "        C_hi[idx] = 0.0;\n";
    o << "        return;\n";
    o << "    }\n";
    o << "    unsigned long long sign_bit = (frac_hi < 0) ? (1ULL << 63) : 0ULL;\n";
    o << "    unsigned long long mag_lo = (frac_hi < 0) ? (~acc_lo + 1ULL) : acc_lo;\n";
    o << "    unsigned long long mag_hi = (frac_hi < 0)\n";
    o << "        ? ((unsigned long long)(~frac_hi) + (mag_lo == 0ULL ? 1ULL : 0ULL))\n";
    o << "        : (unsigned long long)frac_hi;\n";
    o << "    unsigned long long hi64, lo64;\n";
    o << "    int exp_f;\n";
    o << "    if (mag_hi != 0ULL) {\n";
    o << "        int lz = __clzll(mag_hi);\n";
    o << "        hi64 = (mag_hi << lz) | ((lz > 0) ? (mag_lo >> (64 - lz)) : 0ULL);\n";
    o << "        lo64 = (lz > 0) ? (mag_lo << lz) : 0ULL;\n";
    o << "        exp_f = 15 - lz;\n";
    o << "    } else {\n";
    o << "        int lz = __clzll(mag_lo);\n";
    o << "        hi64 = mag_lo << lz;\n";
    o << "        lo64 = 0ULL;\n";
    o << "        exp_f = -49 - lz;\n";
    o << "    }\n";
    o << "    int e_hi = exp_f + shift;\n";
    o << "    if (e_hi >= -900 && e_hi <= 700) {\n";
    o << "        unsigned long long mant_hi = (hi64 >> 11) & 0x000fffffffffffffULL;\n";
    o << "        double f_hi = __longlong_as_double((long long)(sign_bit | ((unsigned long long)(1023 + e_hi) << 52) | mant_hi));\n";
    o << "        unsigned long long rem53 = ((hi64 & 0x7ffULL) << 42) | (lo64 >> 22);\n";
    o << "        double f_lo = 0.0;\n";
    o << "        if (rem53 != 0ULL) {\n";
    o << "            int rlz = __clzll(rem53);\n";
    o << "            int e_lo = e_hi - 42 - rlz;\n";
    o << "            if (e_lo >= -1020) {\n";
    o << "                unsigned long long mant_lo = ((rem53 << rlz) >> 11) & 0x000fffffffffffffULL;\n";
    o << "                f_lo = __longlong_as_double((long long)(sign_bit | ((unsigned long long)(1023 + e_lo) << 52) | mant_lo));\n";
    o << "            }\n";
    o << "        }\n";
    o << "        double p_hi = rgsm_dmul(f_hi, P_hi);\n";
    o << "        double p_err = rgsm_dfma(f_hi, P_hi, -p_hi);\n";
    o << "        double p_lo = rgsm_dfma(f_hi, P_lo, rgsm_dfma(f_lo, P_hi, p_err));\n";
    o << "        C_hi[idx] = rgsm_dadd(p_hi, p_lo);\n";
    o << "        return;\n";
    o << "    }\n";
    o << "    double t0 = (double)frac_hi * 0x1p-48;\n";
    o << "    double t1 = (double)(acc_lo >> 32) * 0x1p-80;\n";
    o << "    double t2 = (double)(acc_lo & 0xffffffffULL) * 0x1p-112;\n";
    o << "    RgsmDD f = rgsm_dd_add(rgsm_two_sum(t0, t1), RgsmDD{t2, 0.0});\n";
    o << "    RgsmDD prod = rgsm_dd_mul(f, RgsmDD{P_hi, P_lo});\n";
    o << "    double out_hi = ldexp(prod.hi, shift);\n";
    o << "    double out_lo = ldexp(prod.lo, shift);\n";
    o << "    C_hi[idx] = rgsm_dadd(out_hi, out_lo);\n";
    o << "    (void)S;\n";
    o << "    (void)BX;\n";
    o << "    (void)BY;\n";
    o << "}\n\n}\n";
    return o.str();
}

inline const char kReproSource[] = R"RGSM(
extern "C" {

__device__ __forceinline__ long long rgsm_shfl_down_ll(long long v, int off) {
    unsigned long long u = (unsigned long long)v;
    int lo = (int)(unsigned)u;
    int hi = (int)(unsigned)(u >> 32);
    lo = __shfl_down_sync(0xffffffffu, lo, off);
    hi = __shfl_down_sync(0xffffffffu, hi, off);
    unsigned long long out = (unsigned long long)(unsigned)lo | ((unsigned long long)(unsigned)hi << 32);
    return (long long)out;
}

__device__ __forceinline__ void rgsm_atomic_add_i64(long long* addr, long long val) {
    atomicAdd((unsigned long long*)addr, (unsigned long long)val);
}

__device__ __forceinline__ void rgsm_normalize(long long* bins) {
    long long carry = 0;
    #pragma unroll 1
    for (int i = 0; i < 67 - 1; ++i) {
        long long v = bins[i] + carry;
        carry = v >> 32;
        bins[i] = v & 0xffffffffLL;
    }
    bins[67 - 1] += carry;
}

__device__ __forceinline__ void rgsm_add_local(long long* bins, unsigned* flags, int* pending, double x) {
    unsigned long long bits = (unsigned long long)__double_as_longlong(x);
    unsigned exp_bits = (unsigned)((bits >> 52) & 0x7ffULL);
    unsigned long long frac = bits & ((1ULL << 52) - 1ULL);
    int neg = (bits >> 63) != 0ULL;
    if (exp_bits == 0x7ffu) {
        if (frac != 0ULL) *flags |= 1u;
        else if (neg) *flags |= 4u;
        else *flags |= 2u;
        return;
    }
    if (exp_bits == 0u && frac == 0ULL) {
        *flags |= neg ? 16u : 8u;
        return;
    }
    *flags |= 8u;
    unsigned long long mant;
    unsigned bit_pos;
    if (exp_bits == 0u) {
        mant = frac;
        bit_pos = 0u;
    } else {
        mant = (1ULL << 52) | frac;
        bit_pos = exp_bits - 1u;
    }
    unsigned limb = bit_pos >> 5;
    unsigned shift = bit_pos & 31u;
    unsigned long long lo = (mant << shift) & 0xffffffffULL;
    unsigned long long upper = mant >> (32u - shift);
    unsigned long long mid = upper & 0xffffffffULL;
    unsigned long long hi = upper >> 32;
    long long s = neg ? -1LL : 1LL;
    if (lo != 0ULL) bins[limb] += s * (long long)lo;
    if (mid != 0ULL) bins[limb + 1u] += s * (long long)mid;
    if (hi != 0ULL) bins[limb + 2u] += s * (long long)hi;
    *pending += 1;
    if (*pending >= 4096) {
        rgsm_normalize(bins);
        *pending = 0;
    }
}

__device__ __forceinline__ double rgsm_finalize(long long* bins, unsigned flags) {
    if ((flags & 1u) != 0u) {
        return __longlong_as_double((long long)0x7ff8000000000000ULL);
    }
    int has_pos = (flags & 2u) != 0u;
    int has_neg = (flags & 4u) != 0u;
    if (has_pos && has_neg) return __longlong_as_double((long long)0x7ff8000000000000ULL);
    if (has_pos) return __longlong_as_double(0x7ff0000000000000LL);
    if (has_neg) return __longlong_as_double((long long)0xfff0000000000000ULL);
    long long carry = 0;
    for (int i = 0; i < 66; ++i) {
        long long v = bins[i] + carry;
        carry = v >> 32;
        bins[i] = v & 0xffffffffLL;
    }
    bins[66] += carry;
    int negative = bins[66] < 0;
    unsigned mag[67];
    unsigned long long top_extra = 0ULL;
    if (!negative) {
        for (int i = 0; i < 66; ++i) mag[i] = (unsigned)bins[i];
        unsigned long long top = (unsigned long long)bins[66];
        mag[66] = (unsigned)(top & 0xffffffffULL);
        top_extra = top >> 32;
    } else {
        long long borrow = 0;
        for (int i = 0; i < 66; ++i) {
            long long v = -bins[i] - borrow;
            if (v < 0) {
                mag[i] = (unsigned)(v + (1LL << 32));
                borrow = 1;
            } else {
                mag[i] = (unsigned)v;
                borrow = 0;
            }
        }
        unsigned long long top = (unsigned long long)(-bins[66] - borrow);
        mag[66] = (unsigned)(top & 0xffffffffULL);
        top_extra = top >> 32;
    }
    if (top_extra > 0ULL) {
        return __longlong_as_double((long long)(negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
    }
    int hi_idx = -1;
    for (int i = 66; i >= 0; --i) {
        if (mag[i] != 0u) { hi_idx = i; break; }
    }
    if (hi_idx < 0) {
        int only_neg = ((flags & 16u) != 0u) && ((flags & 8u) == 0u);
        return only_neg ? -0.0 : 0.0;
    }
    int bit_in_limb = 31 - __clz((int)mag[hi_idx]);
    int msb_bit = hi_idx * 32 + bit_in_limb;
    int e_msb = msb_bit + (-1074);
    if (e_msb > 1023) {
        return __longlong_as_double((long long)(negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
    }
    unsigned long long sign_bit = negative ? (1ULL << 63) : 0ULL;
    if (e_msb < -1022) {
        unsigned long long lo_w = (unsigned long long)mag[0];
        unsigned long long hi_w = (unsigned long long)mag[1] & ((1ULL << 20) - 1ULL);
        return __longlong_as_double((long long)(sign_bit | lo_w | (hi_w << 32)));
    }
    int lsb_bit = msb_bit - 52;
    int l0 = lsb_bit >> 5;
    unsigned s = (unsigned)(lsb_bit & 31);
    unsigned long long w0 = (unsigned long long)mag[l0];
    unsigned long long w1 = (l0 + 1 < 67) ? (unsigned long long)mag[l0 + 1] : 0ULL;
    unsigned long long w2 = (s > 11u && l0 + 2 < 67) ? (unsigned long long)mag[l0 + 2] : 0ULL;
    unsigned long long sig = ((w0 >> s) | (w1 << (32u - s)) | (s > 11u ? (w2 << (64u - s)) : 0ULL)) & ((1ULL << 53) - 1ULL);
    if (lsb_bit > 0) {
        int gbit = lsb_bit - 1;
        int gl = gbit >> 5;
        unsigned gb = (unsigned)(gbit & 31);
        unsigned long long guard = ((unsigned long long)mag[gl] >> gb) & 1ULL;
        int sticky = (gb > 0u) && ((mag[gl] & ((1u << gb) - 1u)) != 0u);
        if (!sticky) {
            for (int k = 0; k < gl; ++k) {
                if (mag[k] != 0u) { sticky = 1; break; }
            }
        }
        if (guard == 1ULL && (sticky || ((sig & 1ULL) == 1ULL))) sig += 1ULL;
    }
    unsigned long long biased = (unsigned long long)(e_msb + 1023);
    if (sig == (1ULL << 53)) {
        sig >>= 1;
        biased += 1ULL;
        if (biased >= 0x7ffULL) {
            return __longlong_as_double((long long)(negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL));
        }
    }
    unsigned long long frac = sig & ((1ULL << 52) - 1ULL);
    return __longlong_as_double((long long)(sign_bit | (biased << 52) | frac));
}

__global__ void rgsm_jit_repro_sum_rows(
    const double* __restrict__ x,
    unsigned long long rows,
    unsigned long long width,
    double* __restrict__ out) {
    constexpr int BLOCK = RGSM_BLOCK;
    constexpr int IPT = RGSM_IPT;
    constexpr int STAGE = RGSM_STAGE;
    long long bins[67];
    __shared__ long long s_bins[67];
    __shared__ unsigned s_flags;
#if RGSM_STAGE == 1
    __shared__ long long w_bins[RGSM_BLOCK / 32][67];
    __shared__ unsigned w_flags[RGSM_BLOCK / 32];
#endif
    for (unsigned long long row = (unsigned long long)blockIdx.x; row < rows; row += (unsigned long long)gridDim.x) {
        const double* rowp = x + row * width;
        #pragma unroll
        for (int i = 0; i < 67; ++i) bins[i] = 0;
        unsigned flags = 0u;
        int pending = 0;
        unsigned long long stride = (unsigned long long)BLOCK * (unsigned long long)IPT;
        for (unsigned long long base = 0; base < width; base += stride) {
            unsigned long long i0 = base + (unsigned long long)threadIdx.x;
            #pragma unroll
            for (int j = 0; j < IPT; ++j) {
                unsigned long long i = i0 + (unsigned long long)j * (unsigned long long)BLOCK;
                if (i < width) rgsm_add_local(bins, &flags, &pending, rowp[i]);
            }
        }
        rgsm_normalize(bins);
#if RGSM_STAGE == 0
        for (int i = (int)threadIdx.x; i < 67; i += BLOCK) s_bins[i] = 0;
        if (threadIdx.x == 0) s_flags = 0u;
        __syncthreads();
        for (int i = 0; i < 67; ++i) {
            if (bins[i] != 0) rgsm_atomic_add_i64(&s_bins[i], bins[i]);
        }
        if (flags != 0u) atomicOr(&s_flags, flags);
        __syncthreads();
        if (threadIdx.x == 0) {
            rgsm_normalize(s_bins);
            out[row] = (width == 0ULL) ? 0.0 : rgsm_finalize(s_bins, s_flags);
        }
        __syncthreads();
#else
        int warp = (int)threadIdx.x >> 5;
        int lane = (int)threadIdx.x & 31;
        #pragma unroll 1
        for (int limb = 0; limb < 67; ++limb) {
            long long v = bins[limb];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += rgsm_shfl_down_ll(v, off);
            if (lane == 0) w_bins[warp][limb] = v;
        }
        unsigned wf = flags;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wf |= __shfl_down_sync(0xffffffffu, wf, off);
        if (lane == 0) w_flags[warp] = wf;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int i = 0; i < 67; ++i) s_bins[i] = 0;
            s_flags = 0u;
            constexpr int nwarps = BLOCK / 32;
            for (int w = 0; w < nwarps; ++w) {
                for (int i = 0; i < 67; ++i) s_bins[i] += w_bins[w][i];
                s_flags |= w_flags[w];
            }
            rgsm_normalize(s_bins);
            out[row] = (width == 0ULL) ? 0.0 : rgsm_finalize(s_bins, s_flags);
        }
        __syncthreads();
#endif
        (void)STAGE;
    }
}

}
)RGSM";

inline std::string emit_repro_rows_source(int block, int items, int stage) {
    if (!(block == 128 || block == 256 || block == 512)) {
        throw std::runtime_error("repro block_size must be 128, 256, or 512");
    }
    if (!(items == 4 || items == 8 || items == 16)) {
        throw std::runtime_error("repro items_per_thread must be 4, 8, or 16");
    }
    if (!(stage == 0 || stage == 1)) {
        throw std::runtime_error("repro stage_strategy must be 0 or 1");
    }
    std::string src(kReproSource);
    replace_all(src, "RGSM_BLOCK", std::to_string(block));
    replace_all(src, "RGSM_IPT", std::to_string(items));
    replace_all(src, "RGSM_STAGE", std::to_string(stage));
    return src;
}

inline int host_clz32(unsigned x) { return x == 0u ? 32 : __builtin_clz(x); }

inline int host_clz64(unsigned long long x) { return x == 0ULL ? 64 : __builtin_clzll(x); }

inline double bits_to_f64(unsigned long long u) {
    double d = 0.0;
    std::memcpy(&d, &u, sizeof(d));
    return d;
}

inline unsigned long long f64_to_bits(double d) {
    unsigned long long u = 0;
    std::memcpy(&u, &d, sizeof(u));
    return u;
}

// Host twin of the JIT/AOT 67-limb adder. Order-invariant and bit-exact with
// the device kernel when every limb stays inside i64 (the normalize cadence).
inline double cpu_repro_sum(const double* x, std::size_t n) {
    if (n == 0) {
        return 0.0;
    }
    long long bins[kReproLimbs];
    for (int i = 0; i < kReproLimbs; ++i) {
        bins[i] = 0;
    }
    unsigned flags = 0u;
    int pending = 0;
    for (std::size_t k = 0; k < n; ++k) {
        unsigned long long bits = f64_to_bits(x[k]);
        unsigned exp_bits = static_cast<unsigned>((bits >> 52) & 0x7ffULL);
        unsigned long long frac = bits & ((1ULL << 52) - 1ULL);
        int neg = (bits >> 63) != 0ULL;
        if (exp_bits == 0x7ffu) {
            if (frac != 0ULL) {
                flags |= kFlagNan;
            } else if (neg) {
                flags |= kFlagNegInf;
            } else {
                flags |= kFlagPosInf;
            }
            continue;
        }
        if (exp_bits == 0u && frac == 0ULL) {
            flags |= neg ? kFlagNegZero : kFlagPosOrNonzero;
            continue;
        }
        flags |= kFlagPosOrNonzero;
        unsigned long long mant = 0;
        unsigned bit_pos = 0;
        if (exp_bits == 0u) {
            mant = frac;
            bit_pos = 0u;
        } else {
            mant = (1ULL << 52) | frac;
            bit_pos = exp_bits - 1u;
        }
        unsigned limb = bit_pos >> 5;
        unsigned shift = bit_pos & 31u;
        unsigned long long lo = (mant << shift) & 0xffffffffULL;
        unsigned long long upper = mant >> (32u - shift);
        unsigned long long mid = upper & 0xffffffffULL;
        unsigned long long hi = upper >> 32;
        long long s = neg ? -1LL : 1LL;
        if (lo != 0ULL) {
            bins[limb] += s * static_cast<long long>(lo);
        }
        if (mid != 0ULL) {
            bins[limb + 1u] += s * static_cast<long long>(mid);
        }
        if (hi != 0ULL) {
            bins[limb + 2u] += s * static_cast<long long>(hi);
        }
        pending += 1;
        if (pending >= kNormalizeInterval) {
            long long carry = 0;
            for (int i = 0; i < kReproLimbs - 1; ++i) {
                long long v = bins[i] + carry;
                carry = v >> 32;
                bins[i] = v & 0xffffffffLL;
            }
            bins[kReproLimbs - 1] += carry;
            pending = 0;
        }
    }
    long long carry = 0;
    for (int i = 0; i < kReproLimbs - 1; ++i) {
        long long v = bins[i] + carry;
        carry = v >> 32;
        bins[i] = v & 0xffffffffLL;
    }
    bins[kReproLimbs - 1] += carry;
    if ((flags & kFlagNan) != 0u) {
        return bits_to_f64(kCanonicalNanBits);
    }
    bool has_pos = (flags & kFlagPosInf) != 0u;
    bool has_neg = (flags & kFlagNegInf) != 0u;
    if (has_pos && has_neg) {
        return bits_to_f64(kCanonicalNanBits);
    }
    if (has_pos) {
        return bits_to_f64(0x7ff0000000000000ULL);
    }
    if (has_neg) {
        return bits_to_f64(0xfff0000000000000ULL);
    }
    carry = 0;
    for (int i = 0; i < kReproLimbs - 1; ++i) {
        long long v = bins[i] + carry;
        carry = v >> 32;
        bins[i] = v & 0xffffffffLL;
    }
    bins[kReproLimbs - 1] += carry;
    int negative = bins[kReproLimbs - 1] < 0;
    unsigned mag[kReproLimbs];
    unsigned long long top_extra = 0ULL;
    if (!negative) {
        for (int i = 0; i < kReproLimbs - 1; ++i) {
            mag[i] = static_cast<unsigned>(bins[i]);
        }
        unsigned long long top = static_cast<unsigned long long>(bins[kReproLimbs - 1]);
        mag[kReproLimbs - 1] = static_cast<unsigned>(top & 0xffffffffULL);
        top_extra = top >> 32;
    } else {
        long long borrow = 0;
        for (int i = 0; i < kReproLimbs - 1; ++i) {
            long long v = -bins[i] - borrow;
            if (v < 0) {
                mag[i] = static_cast<unsigned>(v + (1LL << 32));
                borrow = 1;
            } else {
                mag[i] = static_cast<unsigned>(v);
                borrow = 0;
            }
        }
        unsigned long long top = static_cast<unsigned long long>(-bins[kReproLimbs - 1] - borrow);
        mag[kReproLimbs - 1] = static_cast<unsigned>(top & 0xffffffffULL);
        top_extra = top >> 32;
    }
    if (top_extra > 0ULL) {
        return bits_to_f64(negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL);
    }
    int hi_idx = -1;
    for (int i = kReproLimbs - 1; i >= 0; --i) {
        if (mag[i] != 0u) {
            hi_idx = i;
            break;
        }
    }
    if (hi_idx < 0) {
        bool only_neg = ((flags & kFlagNegZero) != 0u) && ((flags & kFlagPosOrNonzero) == 0u);
        return only_neg ? -0.0 : 0.0;
    }
    int bit_in_limb = 31 - host_clz32(mag[hi_idx]);
    int msb_bit = hi_idx * 32 + bit_in_limb;
    int e_msb = msb_bit + kReproMinExp;
    if (e_msb > 1023) {
        return bits_to_f64(negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL);
    }
    unsigned long long sign_bit = negative ? (1ULL << 63) : 0ULL;
    if (e_msb < -1022) {
        unsigned long long lo_w = mag[0];
        unsigned long long hi_w = static_cast<unsigned long long>(mag[1]) & ((1ULL << 20) - 1ULL);
        return bits_to_f64(sign_bit | lo_w | (hi_w << 32));
    }
    int lsb_bit = msb_bit - 52;
    int l0 = lsb_bit >> 5;
    unsigned sft = static_cast<unsigned>(lsb_bit & 31);
    unsigned long long w0 = mag[l0];
    unsigned long long w1 = (l0 + 1 < kReproLimbs) ? mag[l0 + 1] : 0ULL;
    unsigned long long w2 = (sft > 11u && l0 + 2 < kReproLimbs) ? mag[l0 + 2] : 0ULL;
    unsigned long long sig =
        ((w0 >> sft) | (w1 << (32u - sft)) | (sft > 11u ? (w2 << (64u - sft)) : 0ULL)) & ((1ULL << 53) - 1ULL);
    if (lsb_bit > 0) {
        int gbit = lsb_bit - 1;
        int gl = gbit >> 5;
        unsigned gb = static_cast<unsigned>(gbit & 31);
        unsigned long long guard = (static_cast<unsigned long long>(mag[gl]) >> gb) & 1ULL;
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
    unsigned long long biased = static_cast<unsigned long long>(e_msb + 1023);
    if (sig == (1ULL << 53)) {
        sig >>= 1;
        biased += 1ULL;
        if (biased >= 0x7ffULL) {
            return bits_to_f64(negative ? 0xfff0000000000000ULL : 0x7ff0000000000000ULL);
        }
    }
    unsigned long long frac_out = sig & ((1ULL << 52) - 1ULL);
    return bits_to_f64(sign_bit | (biased << 52) | frac_out);
}

inline void crt_add_term(
    long long& acc_hi, unsigned long long& acc_lo, int c_hat, unsigned long long o_lo, unsigned long long o_hi) {
    int mag = (c_hat < 0) ? -c_hat : c_hat;
    unsigned __int128 prod = static_cast<unsigned __int128>(o_lo) * static_cast<unsigned long long>(mag);
    unsigned long long u_lo = static_cast<unsigned long long>(prod);
    unsigned long long u_hi =
        o_hi * static_cast<unsigned long long>(mag) + static_cast<unsigned long long>(prod >> 64);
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

// Round-to-nearest Q16.112 epilogue. Mirrors the JIT kernel, including the
// fast integer path and the ldexp fallback outside exponent [-900, 700].
inline double host_crt_rn(
    const int* c_mod, unsigned long long idx, unsigned long long tot, int a_sh, int b_sh, const Q112Tables& t) {
    if (a_sh == kScaleNonFinite || b_sh == kScaleNonFinite) {
        return bits_to_f64(kCanonicalNanBits);
    }
    long long acc_hi = 0;
    unsigned long long acc_lo = 0ULL;
    for (int r = 0; r < t.s; ++r) {
        int c_raw = c_mod[static_cast<unsigned long long>(r) * tot + idx];
        int c_hat = barrett39_centered(c_raw, t.m[r], t.half_m[r], t.barrett39[r]);
        crt_add_term(acc_hi, acc_lo, c_hat, t.omega_lo[r], t.omega_hi[r]);
    }
    long long frac_hi = (acc_hi << 16) >> 16;
    int shift = -(a_sh + b_sh);
    if (frac_hi == 0 && acc_lo == 0ULL) {
        return 0.0;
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
        int lz = host_clz64(mag_hi);
        hi64 = (mag_hi << lz) | ((lz > 0) ? (mag_lo >> (64 - lz)) : 0ULL);
        lo64 = (lz > 0) ? (mag_lo << lz) : 0ULL;
        exp_f = 15 - lz;
    } else {
        int lz = host_clz64(mag_lo);
        hi64 = mag_lo << lz;
        lo64 = 0ULL;
        exp_f = -49 - lz;
    }
    int e_hi = exp_f + shift;
    if (e_hi >= -900 && e_hi <= 700) {
        unsigned long long mant_hi = (hi64 >> 11) & 0x000fffffffffffffULL;
        double f_hi = bits_to_f64(sign_bit | (static_cast<unsigned long long>(1023 + e_hi) << 52) | mant_hi);
        unsigned long long rem53 = ((hi64 & 0x7ffULL) << 42) | (lo64 >> 22);
        double f_lo = 0.0;
        if (rem53 != 0ULL) {
            int rlz = host_clz64(rem53);
            int e_lo = e_hi - 42 - rlz;
            if (e_lo >= -1020) {
                unsigned long long mant_lo = ((rem53 << rlz) >> 11) & 0x000fffffffffffffULL;
                f_lo = bits_to_f64(sign_bit | (static_cast<unsigned long long>(1023 + e_lo) << 52) | mant_lo);
            }
        }
        double p_hi = f_hi * t.p_hi;
        double p_err = std::fma(f_hi, t.p_hi, -p_hi);
        double p_lo = std::fma(f_hi, t.p_lo, std::fma(f_lo, t.p_hi, p_err));
        return p_hi + p_lo;
    }
    double t0 = static_cast<double>(frac_hi) * 0x1p-48;
    double t1 = static_cast<double>(acc_lo >> 32) * 0x1p-80;
    double t2 = static_cast<double>(acc_lo & 0xffffffffULL) * 0x1p-112;
    DD f = dd_add(two_sum(t0, t1), DD{t2, 0.0});
    DD prod = dd_mul(f, DD{t.p_hi, t.p_lo});
    return std::ldexp(prod.hi, shift) + std::ldexp(prod.lo, shift);
}

// ---------------------------------------------------------------------------
// Online Bayesian linear bandit. Reward is ln(elapsed_ms * 1e6). LinLCB
// minimizes that cost. Each arm keeps a Gaussian posterior (mu, Sigma).
// ---------------------------------------------------------------------------

inline constexpr int kBanditDim = 4;
inline constexpr int kBanditArms = 18;
inline constexpr double kBanditNoise = 0.05;
inline constexpr double kBanditPriorVar = 25.0;
inline constexpr double kBanditBeta = 1.0;

struct BanditArm {
    int block_size;
    int items_per_thread;
    int stage_strategy;
    double mu[kBanditDim];
    double sigma[kBanditDim][kBanditDim];
    int nobs;
};

struct BanditScore {
    double lcb;
    double mean;
    double stddev;
};

inline void bandit_context(double rows, double width, double x[kBanditDim]) {
    // Keep the same logs for finite in-domain sizes. A non-finite component
    // (NaN input, or rows*width overflowing to inf) is replaced by 0 so the
    // posterior and LinLCB comparisons stay finite.
    double r = std::isfinite(rows) ? rows : 0.0;
    double w = std::isfinite(width) ? width : 0.0;
    x[0] = 1.0;
    x[1] = std::log(1.0 + r);
    x[2] = std::log(1.0 + w);
    double prod = r * w;
    if (!std::isfinite(prod)) {
        prod = 1.0e300;
    }
    x[3] = std::log(1.0 + prod);
    if (!std::isfinite(x[1])) {
        x[1] = 0.0;
    }
    if (!std::isfinite(x[2])) {
        x[2] = 0.0;
    }
    if (!std::isfinite(x[3])) {
        x[3] = 0.0;
    }
}

inline double bandit_dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

inline void bandit_sym_mv(const double s[kBanditDim][kBanditDim], const double* x, double* out) {
    for (int i = 0; i < kBanditDim; ++i) {
        double acc = 0.0;
        for (int j = 0; j < kBanditDim; ++j) {
            acc += s[i][j] * x[j];
        }
        out[i] = acc;
    }
}

inline void bandit_reset_arm(BanditArm& a, int block, int items, int stage) {
    a.block_size = block;
    a.items_per_thread = items;
    a.stage_strategy = stage;
    a.nobs = 0;
    for (int i = 0; i < kBanditDim; ++i) {
        a.mu[i] = 0.0;
        for (int j = 0; j < kBanditDim; ++j) {
            a.sigma[i][j] = (i == j) ? kBanditPriorVar : 0.0;
        }
    }
}

inline BanditScore bandit_score(const BanditArm& a, const double* x) {
    BanditScore s;
    if (a.nobs <= 0) {
        s.mean = 0.0;
        s.stddev = 1.0e9;
        s.lcb = -1.0e300;
        return s;
    }
    double sx[kBanditDim];
    bandit_sym_mv(a.sigma, x, sx);
    double var = bandit_dot(x, sx);
    if (!std::isfinite(var) || var < 0.0) {
        var = 0.0;
    }
    s.mean = bandit_dot(x, a.mu);
    if (!std::isfinite(s.mean)) {
        s.mean = 1.0e300;
        s.stddev = 0.0;
        s.lcb = 1.0e300;
        return s;
    }
    s.stddev = std::sqrt(var);
    if (!std::isfinite(s.stddev)) {
        s.stddev = 0.0;
    }
    s.lcb = s.mean - kBanditBeta * s.stddev;
    if (!std::isfinite(s.lcb)) {
        s.lcb = s.mean;
    }
    return s;
}

class GpuBayesianBandit {
public:
    GpuBayesianBandit() { reset(); }

    void reset() {
        int idx = 0;
        const int blocks[3] = {128, 256, 512};
        const int items[3] = {4, 8, 16};
        for (int b = 0; b < 3; ++b) {
            for (int it = 0; it < 3; ++it) {
                for (int st = 0; st < 2; ++st) {
                    bandit_reset_arm(arms_[idx], blocks[b], items[it], st);
                    ++idx;
                }
            }
        }
    }

    int size() const { return kBanditArms; }

    const BanditArm& arm(int i) const { return arms_[i]; }

    int default_index() const {
        for (int i = 0; i < kBanditArms; ++i) {
            if (arms_[i].block_size == 256 && arms_[i].items_per_thread == 4 && arms_[i].stage_strategy == 0) {
                return i;
            }
        }
        return 0;
    }

    // LinLCB. Unseen arms share LCB -1e300; the smallest index among them wins,
    // so the first pass tries every arm once. Ties after that prefer fewer pulls.
    int select(double rows, double width, BanditScore* score_out) const {
        double x[kBanditDim];
        bandit_context(rows, width, x);
        int best = 0;
        BanditScore best_s = bandit_score(arms_[0], x);
        for (int i = 1; i < kBanditArms; ++i) {
            BanditScore s = bandit_score(arms_[i], x);
            bool take = false;
            double gap = s.lcb - best_s.lcb;
            if (gap < -1.0e-12) {
                take = true;
            } else if (gap <= 1.0e-12) {
                if (arms_[i].nobs < arms_[best].nobs ||
                    (arms_[i].nobs == arms_[best].nobs && i < best)) {
                    take = true;
                }
            }
            if (take) {
                best = i;
                best_s = s;
            }
        }
        if (score_out) {
            *score_out = best_s;
        }
        return best;
    }

    // Greedy posterior mean among arms that have been observed.
    int exploit(double rows, double width) const {
        double x[kBanditDim];
        bandit_context(rows, width, x);
        int best = -1;
        double best_mean = 0.0;
        for (int i = 0; i < kBanditArms; ++i) {
            if (arms_[i].nobs <= 0) {
                continue;
            }
            BanditScore s = bandit_score(arms_[i], x);
            if (best < 0 || s.mean < best_mean) {
                best = i;
                best_mean = s.mean;
            }
        }
        return best < 0 ? 0 : best;
    }

    void update(int arm, double rows, double width, double elapsed_ms) {
        if (arm < 0 || arm >= kBanditArms) {
            throw std::runtime_error("bandit arm index out of range");
        }
        if (!std::isfinite(rows) || !std::isfinite(width) || !std::isfinite(elapsed_ms)) {
            return;
        }
        double x[kBanditDim];
        bandit_context(rows, width, x);
        for (int i = 0; i < kBanditDim; ++i) {
            if (!std::isfinite(x[i])) {
                return;
            }
        }
        double ms = elapsed_ms;
        if (!(ms > 0.0)) {
            ms = 1.0e-9;
        }
        double y = std::log(ms * 1.0e6);
        if (!std::isfinite(y)) {
            return;
        }
        BanditArm& a = arms_[arm];
        double sx[kBanditDim];
        bandit_sym_mv(a.sigma, x, sx);
        double denom = kBanditNoise + bandit_dot(x, sx);
        // A negative denom is a non-PSD covariance, not a tiny positive value.
        // Clamping it to 1e-18 blows the rank-one update up to inf/NaN.
        if (!std::isfinite(denom) || !(denom > 0.0)) {
            return;
        }
        double innov = y - bandit_dot(x, a.mu);
        if (!std::isfinite(innov)) {
            return;
        }
        for (int i = 0; i < kBanditDim; ++i) {
            a.mu[i] += (sx[i] / denom) * innov;
            for (int j = 0; j < kBanditDim; ++j) {
                a.sigma[i][j] -= sx[i] * sx[j] / denom;
            }
        }
        for (int i = 0; i < kBanditDim; ++i) {
            for (int j = i + 1; j < kBanditDim; ++j) {
                double v = 0.5 * (a.sigma[i][j] + a.sigma[j][i]);
                a.sigma[i][j] = v;
                a.sigma[j][i] = v;
            }
            if (a.sigma[i][i] < 1.0e-12) {
                a.sigma[i][i] = 1.0e-12;
            }
        }
        a.nobs += 1;
    }

private:
    BanditArm arms_[kBanditArms];
};

inline std::string ptx_cache_dir() {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg != nullptr && xdg[0] != '\0') {
        return std::string(xdg) + "/rgsafemath/nvrtc_ptx";
    }
    return std::string("/tmp/rgsafemath_nvrtc_cache");
}

inline bool mkdir_one(const std::string& path, bool leaf) {
    if (path.empty() || path == "/") {
        return true;
    }
    if (::mkdir(path.c_str(), 0700) == 0) {
        ::chmod(path.c_str(), 0700);
        return true;
    }
    if (errno != EEXIST) {
        return false;
    }
    // Parents such as /tmp are not owned by us. Only the cache directory
    // itself must be a real directory we own, and not group/world writable.
    // EEXIST is also returned for a symlink to an existing directory.
    if (!leaf) {
        return true;
    }
    struct stat st;
    if (::lstat(path.c_str(), &st) != 0) {
        return false;
    }
    if (!S_ISDIR(st.st_mode)) {
        return false;
    }
    if (st.st_uid != ::geteuid()) {
        return false;
    }
    if ((st.st_mode & 022) != 0) {
        if (::chmod(path.c_str(), 0700) != 0) {
            return false;
        }
    }
    return true;
}

inline bool mkdir_p(const std::string& path) {
    std::string cur;
    cur.reserve(path.size());
    for (std::size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            std::string part = cur;
            if (!part.empty() && part.back() == '/') {
                part.pop_back();
            }
            if (!part.empty() && !mkdir_one(part, false)) {
                return false;
            }
        }
    }
    return mkdir_one(path, true);
}

inline bool write_all_fd(int fd, const char* data, std::size_t n) {
    while (n > 0) {
        ssize_t w = ::write(fd, data, n);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (w == 0) {
            return false;
        }
        data += static_cast<std::size_t>(w);
        n -= static_cast<std::size_t>(w);
    }
    return true;
}

// key + newline + ptx, then a trailer hash so a torn publish fails closed.
inline bool read_ptx_cache(const std::string& path, const std::string& key, std::string& ptx) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string file = ss.str();
    const std::size_t kMaxCacheBytes = 16u * 1024u * 1024u;
    if (file.size() > kMaxCacheBytes) {
        return false;
    }
    const std::string marker = "\n#rgsm ";
    std::size_t pos = file.rfind(marker);
    if (pos == std::string::npos) {
        return false;
    }
    std::string body = file.substr(0, pos);
    std::string tag = file.substr(pos + marker.size());
    if (tag.empty() || tag.back() != '\n') {
        return false;
    }
    tag.pop_back();
    if (tag != hex_ull(fnv1a64(body))) {
        return false;
    }
    std::string magic = key + "\n";
    if (body.size() < magic.size() || body.compare(0, magic.size(), magic) != 0) {
        return false;
    }
    ptx = body.substr(magic.size());
    if (ptx.empty() || ptx.find(".version") == std::string::npos) {
        return false;
    }
    return true;
}

// Unique temp in the same directory, fsync, then rename. Readers see either
// the previous complete file or the new one. A shared path+".tmp" name lets
// one writer rename another writer's incomplete contents into place.
inline bool write_ptx_cache(const std::string& path, const std::string& key, const std::string& ptx) {
    if (key.empty() || ptx.empty() || key.find('\n') != std::string::npos) {
        return false;
    }
    if (ptx.find(".version") == std::string::npos) {
        return false;
    }
    std::string body;
    body.reserve(key.size() + 1 + ptx.size());
    body.append(key);
    body.push_back('\n');
    body.append(ptx);
    std::string file = body;
    file.append("\n#rgsm ");
    file.append(hex_ull(fnv1a64(body)));
    file.push_back('\n');
    std::string tmpl = path + ".XXXXXX";
    std::vector<char> name(tmpl.begin(), tmpl.end());
    name.push_back('\0');
    int fd = ::mkstemp(name.data());
    if (fd < 0) {
        return false;
    }
    bool ok = write_all_fd(fd, file.data(), file.size());
    if (ok && ::fsync(fd) != 0) {
        ok = false;
    }
    if (::close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        ::unlink(name.data());
        return false;
    }
    if (::rename(name.data(), path.c_str()) != 0) {
        ::unlink(name.data());
        return false;
    }
    std::size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        std::string dir = path.substr(0, slash);
        int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) {
            ::fsync(dfd);
            ::close(dfd);
        }
    }
    return true;
}

#ifndef RGSM_NVRTC_JIT_NO_CUDA

enum class FetchMode { PreferCache, ForceNvrtc };

struct CachedKernel {
    std::string key;
    std::string name;
    std::string ptx;
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    CachedKernel() = default;
    CachedKernel(const CachedKernel&) = delete;
    CachedKernel& operator=(const CachedKernel&) = delete;
    ~CachedKernel() {
        if (module != nullptr) {
            cuModuleUnload(module);
            module = nullptr;
            function = nullptr;
        }
    }
};

inline void throw_cu(CUresult rc, const char* what) {
    const char* name = nullptr;
    const char* estr = nullptr;
    cuGetErrorName(rc, &name);
    cuGetErrorString(rc, &estr);
    std::ostringstream o;
    o << what << " (" << (name ? name : "?") << ": " << (estr ? estr : "?") << ")";
    throw std::runtime_error(o.str());
}

inline void throw_nvrtc(nvrtcResult rc, nvrtcProgram prog, const char* what) {
    std::ostringstream o;
    o << what << " nvrtc=" << (int)rc;
    if (prog) {
        std::size_t sz = 0;
        if (nvrtcGetProgramLogSize(prog, &sz) == NVRTC_SUCCESS && sz > 1) {
            std::string log(sz, '\0');
            nvrtcGetProgramLog(prog, log.data());
            o << "\n" << log;
        }
    }
    throw std::runtime_error(o.str());
}

struct NvrtcProgramOwner {
    nvrtcProgram prog = nullptr;
    NvrtcProgramOwner() = default;
    NvrtcProgramOwner(const NvrtcProgramOwner&) = delete;
    NvrtcProgramOwner& operator=(const NvrtcProgramOwner&) = delete;
    ~NvrtcProgramOwner() {
        if (prog != nullptr) {
            nvrtcDestroyProgram(&prog);
            prog = nullptr;
        }
    }
};

struct PrimaryCtxRetain {
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    bool live = false;
    PrimaryCtxRetain() = default;
    PrimaryCtxRetain(const PrimaryCtxRetain&) = delete;
    PrimaryCtxRetain& operator=(const PrimaryCtxRetain&) = delete;
    void retain(CUdevice d) {
        CUcontext out = nullptr;
        CUresult cr = cuDevicePrimaryCtxRetain(&out, d);
        if (cr != CUDA_SUCCESS) {
            throw_cu(cr, "cuDevicePrimaryCtxRetain");
        }
        dev = d;
        ctx = out;
        live = true;
    }
    ~PrimaryCtxRetain() {
        if (live) {
            cuDevicePrimaryCtxRelease(dev);
            live = false;
            ctx = nullptr;
        }
    }
};

class NvrtcJit {
public:
    NvrtcJit() {
        cudaError_t er = cudaFree(0);
        if (er != cudaSuccess) {
            throw std::runtime_error(std::string("cudaFree(0) failed: ") + cudaGetErrorString(er));
        }
        CUresult cr = cuInit(0);
        if (cr != CUDA_SUCCESS) {
            throw_cu(cr, "cuInit");
        }
        cr = cuDeviceGet(&device_, 0);
        if (cr != CUDA_SUCCESS) {
            throw_cu(cr, "cuDeviceGet");
        }
        primary_.retain(device_);
        cr = cuCtxSetCurrent(primary_.ctx);
        if (cr != CUDA_SUCCESS) {
            throw_cu(cr, "cuCtxSetCurrent");
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
            throw std::runtime_error("cudaGetDeviceProperties failed");
        }
        major_ = prop.major;
        minor_ = prop.minor;
        device_name_ = prop.name;
        int runtime = 0;
        cudaRuntimeGetVersion(&runtime);
        runtime_version_ = runtime;
        int nv_maj = 0;
        int nv_min = 0;
        nvrtcVersion(&nv_maj, &nv_min);
        nvrtc_major_ = nv_maj;
        nvrtc_minor_ = nv_min;
        arch_ = "compute_" + std::to_string(major_) + std::to_string(minor_);
        cache_dir_ = ptx_cache_dir();
        disk_ok_ = mkdir_p(cache_dir_);
    }

    ~NvrtcJit() {
        // Modules belong to the retained primary context. Unload them while
        // that context is current, then let primary_ drop the retain.
        activate();
        kernels_.clear();
    }

    NvrtcJit(const NvrtcJit&) = delete;
    NvrtcJit& operator=(const NvrtcJit&) = delete;

    int major() const { return major_; }
    int minor() const { return minor_; }
    int runtime_version() const { return runtime_version_; }
    const std::string& device_name() const { return device_name_; }
    const std::string& arch() const { return arch_; }
    const std::string& cache_dir() const { return cache_dir_; }
    double last_ms() const { return last_ms_; }
    double last_nvrtc_ms() const { return last_nvrtc_ms_; }
    const char* last_origin() const { return last_origin_; }

    void clear_memory() {
        activate();
        kernels_.clear();
    }

    const CachedKernel& q112_quantize(int s, int bx, int by, FetchMode mode) {
        Q112Tables t = build_q112_tables(s);
        std::string params = "s=" + std::to_string(s) + ",bx=" + std::to_string(bx) + ",by=" + std::to_string(by);
        return get("rgsm_jit_q112_quantize", params, [&] { return emit_q112_quantize_source(t, bx, by); }, mode);
    }

    const CachedKernel& q112_crt(int s, int bx, int by, FetchMode mode) {
        Q112Tables t = build_q112_tables(s);
        std::string params = "s=" + std::to_string(s) + ",bx=" + std::to_string(bx) + ",by=" + std::to_string(by);
        return get("rgsm_jit_q112_crt_epilogue", params, [&] { return emit_q112_crt_source(t, bx, by); }, mode);
    }

    const CachedKernel& repro_rows(int block, int items, int stage, FetchMode mode) {
        std::string params = "b=" + std::to_string(block) + ",ipt=" + std::to_string(items) + ",st=" + std::to_string(stage);
        return get("rgsm_jit_repro_sum_rows", params, [&] { return emit_repro_rows_source(block, items, stage); }, mode);
    }

    void launch(const CachedKernel& k, dim3 grid, dim3 block, void** args, CUstream stream = nullptr) {
        activate();
        CUresult cr = cuLaunchKernel(
            k.function, grid.x, grid.y, grid.z, block.x, block.y, block.z, 0, stream, args, nullptr);
        if (cr != CUDA_SUCCESS) {
            throw_cu(cr, "cuLaunchKernel");
        }
    }

private:
    const CachedKernel& get(
        const std::string& name,
        const std::string& params,
        const std::function<std::string()>& emit,
        FetchMode mode) {
        auto t0 = std::chrono::steady_clock::now();
        last_nvrtc_ms_ = 0.0;
        std::string source = emit();
        std::string key = std::string("rgsm-nvrtc-v2|") + arch_ + "|cuda" + std::to_string(runtime_version_) +
                          "|nvrtc" + std::to_string(nvrtc_major_) + "." + std::to_string(nvrtc_minor_) +
                          "|fmad=0|std=c++17|" + name + "|" + params + "|src" + hex_ull(fnv1a64(source));
        if (mode == FetchMode::PreferCache) {
            auto it = kernels_.find(key);
            if (it != kernels_.end()) {
                last_origin_ = "memory";
                last_ms_ = elapsed_ms(t0);
                return *it->second;
            }
            std::string disk_ptx;
            if (disk_ok_ && read_disk(key, disk_ptx)) {
                try {
                    auto owned = load_ptx(name, key, disk_ptx);
                    const CachedKernel& ref = store(key, std::move(owned));
                    last_origin_ = "disk";
                    last_ms_ = elapsed_ms(t0);
                    return ref;
                } catch (const std::runtime_error&) {
                    std::remove(disk_path(key).c_str());
                }
            }
        }
        std::string ptx = compile_nvrtc(name, source);
        if (disk_ok_) {
            write_disk(key, ptx);
        }
        auto owned = load_ptx(name, key, ptx);
        const CachedKernel& ref = store(key, std::move(owned));
        last_origin_ = "nvrtc";
        last_ms_ = elapsed_ms(t0);
        return ref;
    }

    static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    std::string compile_nvrtc(const std::string& name, const std::string& source) {
        NvrtcProgramOwner owner;
        nvrtcResult nr = nvrtcCreateProgram(&owner.prog, source.c_str(), (name + ".cu").c_str(), 0, nullptr, nullptr);
        if (nr != NVRTC_SUCCESS) {
            throw_nvrtc(nr, owner.prog, "nvrtcCreateProgram");
        }
        std::string arch_opt = "--gpu-architecture=" + arch_;
        const char* opts[] = {"--fmad=false", arch_opt.c_str(), "--std=c++17"};
        auto c0 = std::chrono::steady_clock::now();
        nr = nvrtcCompileProgram(owner.prog, 3, opts);
        last_nvrtc_ms_ = elapsed_ms(c0);
        if (nr != NVRTC_SUCCESS) {
            throw_nvrtc(nr, owner.prog, "nvrtcCompileProgram");
        }
        std::size_t sz = 0;
        nr = nvrtcGetPTXSize(owner.prog, &sz);
        if (nr != NVRTC_SUCCESS) {
            throw_nvrtc(nr, owner.prog, "nvrtcGetPTXSize");
        }
        std::string ptx(sz, '\0');
        nr = nvrtcGetPTX(owner.prog, ptx.data());
        if (nr != NVRTC_SUCCESS) {
            throw std::runtime_error("nvrtcGetPTX failed");
        }
        if (!ptx.empty() && ptx.back() == '\0') {
            ptx.pop_back();
        }
        return ptx;
    }

    std::unique_ptr<CachedKernel> load_ptx(const std::string& name, const std::string& key, const std::string& ptx) {
        activate();
        char log[8192];
        log[0] = '\0';
        CUjit_option opts2[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* vals2[] = {log, reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(log)))};
        auto owned = std::make_unique<CachedKernel>();
        owned->key = key;
        owned->name = name;
        owned->ptx = ptx;
        CUresult cr = cuModuleLoadDataEx(&owned->module, owned->ptx.c_str(), 2, opts2, vals2);
        if (cr != CUDA_SUCCESS) {
            owned->module = nullptr;
            std::string msg = std::string("cuModuleLoadDataEx failed: ") + log;
            throw_cu(cr, msg.c_str());
        }
        cr = cuModuleGetFunction(&owned->function, owned->module, name.c_str());
        if (cr != CUDA_SUCCESS) {
            throw_cu(cr, "cuModuleGetFunction");
        }
        return owned;
    }

    const CachedKernel& store(const std::string& key, std::unique_ptr<CachedKernel> owned) {
        activate();
        CachedKernel* raw = owned.get();
        kernels_[key] = std::move(owned);
        return *raw;
    }

    std::string disk_path(const std::string& key) const {
        unsigned long long h = fnv1a64(key);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/%016llx.ptx", h);
        return cache_dir_ + buf;
    }

    bool read_disk(const std::string& key, std::string& ptx) const {
        return read_ptx_cache(disk_path(key), key, ptx);
    }

    void write_disk(const std::string& key, const std::string& ptx) const {
        write_ptx_cache(disk_path(key), key, ptx);
    }

    void activate() const {
        if (primary_.live && primary_.ctx != nullptr) {
            cuCtxSetCurrent(primary_.ctx);
        }
    }

    CUdevice device_ = 0;
    PrimaryCtxRetain primary_;
    int major_ = 0;
    int minor_ = 0;
    int runtime_version_ = 0;
    int nvrtc_major_ = 0;
    int nvrtc_minor_ = 0;
    std::string device_name_;
    std::string arch_;
    std::string cache_dir_;
    bool disk_ok_ = false;
    double last_ms_ = 0.0;
    double last_nvrtc_ms_ = 0.0;
    const char* last_origin_ = "none";
    std::unordered_map<std::string, std::unique_ptr<CachedKernel>> kernels_;
};

#endif  // RGSM_NVRTC_JIT_NO_CUDA

}  // namespace nvrtc_jit
}  // namespace rgsm

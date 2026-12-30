// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Standalone CUDA verification & performance test for subtraction-free GTH,
// symmetric conductance LDL^T, cuBLAS FP64 Tensor Core (DMMA) Schur updates,
// batched Dot2 triangular solves, and host-bit-identical CSR Dot2 residuals.
//
// Build on a CUDA host:
//   nvcc -O3 -std=c++17 --fmad=false -Iinclude -Iintegrations/gpu_ozaki \
//     integrations/gpu_ozaki/rgsafemath_gth_gpu.cu \
//     integrations/gpu_ozaki/test_gth_gpu.cu \
//     target/release/librgsafemath.a -lcublas -lm -ldl -lpthread -o test_gth_gpu

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "rgsafemath.h"
#include "rgsafemath_gth_gpu.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e,           \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t _s = (call);                                             \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_s, __FILE__,    \
                    __LINE__);                                                  \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__,  \
                    #cond);                                                     \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t s) : state(s) {}
    uint64_t next() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double stiff_rate(double decades, double zero_prob = 0.2) {
        if (unit() < zero_prob) return 0.0;
        return std::pow(10.0, -decades * unit()) * (1.0 + 0.5 * unit());
    }
};

static double max_rel_diff(const std::vector<double> &a, const std::vector<double> &b) {
    CHECK(a.size() == b.size());
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double denom = std::max({std::abs(a[i]), std::abs(b[i]), 1e-300});
        double rel = std::abs(a[i] - b[i]) / denom;
        if (rel > worst) worst = rel;
    }
    return worst;
}

static void test_batched_nonsym(cudaStream_t stream, int64_t p, int64_t c, int64_t out_cols, int64_t rhs_cols, int64_t batch, int coalesced_soa) {
    SplitMix64 rng(0x123456789ABCDEF0ULL ^ static_cast<uint64_t>(batch * 17 + coalesced_soa * 31));
    int64_t m = p + c;
    int64_t cols = out_cols + rhs_cols;
    int64_t low_n = m * p;
    int64_t up_n = p * cols;
    int64_t next_n = c * cols;

    std::vector<double> h_low(batch * low_n, 0.0);
    std::vector<double> h_up(batch * up_n, 0.0);
    std::vector<double> h_rhs(batch * p * rhs_cols, 0.0);

    auto idx_of = [&](int64_t lane, int64_t elem, int64_t per_front) -> size_t {
        return coalesced_soa ? static_cast<size_t>(elem * batch + lane)
                             : static_cast<size_t>(lane * per_front + elem);
    };

    for (int64_t lane = 0; lane < batch; ++lane) {
        for (int64_t j = 0; j < p; ++j) {
            for (int64_t i = 0; i < m; ++i) {
                if (i != j) {
                    h_low[idx_of(lane, j * m + i, low_n)] = rng.stiff_rate(120.0);
                }
            }
        }
        for (int64_t q = 0; q < out_cols; ++q) {
            for (int64_t i = 0; i < p; ++i) {
                double v = (q + 1 == out_cols) ? (rng.stiff_rate(60.0, 0.0) + 1e-80) : rng.stiff_rate(100.0);
                h_up[idx_of(lane, q * p + i, up_n)] = v;
            }
        }
        for (int64_t r = 0; r < rhs_cols; ++r) {
            for (int64_t i = 0; i < p; ++i) {
                double v = (r == 0) ? 1.0 : (rng.unit() - 0.5) * 4.0;
                h_up[idx_of(lane, (out_cols + r) * p + i, up_n)] = v;
                h_rhs[idx_of(lane, r * p + i, p * rhs_cols)] = v;
            }
        }
    }

    double *d_low = nullptr, *d_up = nullptr, *d_piv = nullptr, *d_next = nullptr;
    double *d_out = nullptr, *d_b_fwd = nullptr, *d_b_adj = nullptr;
    int *d_status = nullptr;
    CUDA_CHECK(cudaMalloc(&d_low, h_low.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_piv, batch * p * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_next, std::max<size_t>(1, batch * next_n) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, batch * p * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b_fwd, h_rhs.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b_adj, h_rhs.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_status, batch * sizeof(int)));

    CUDA_CHECK(cudaMemcpyAsync(d_low, h_low.data(), h_low.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_fwd, h_rhs.data(), h_rhs.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_adj, h_rhs.data(), h_rhs.size() * sizeof(double), cudaMemcpyHostToDevice, stream));

    int rc = rgsafemath_cuda_gth_elim_batched_f64(
        d_low, d_up, d_piv, d_next, d_out, d_status,
        p, c, cols, out_cols, batch, coalesced_soa, 0.0, stream);
    CHECK(rc == 0);

    std::vector<int> h_status(batch, -1);
    std::vector<double> g_piv(batch * p), g_next(batch * next_n);
    std::vector<double> g_fwd(h_rhs.size()), g_adj(h_rhs.size());

    CUDA_CHECK(cudaMemcpyAsync(h_status.data(), d_status, batch * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(g_piv.data(), d_piv, g_piv.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    if (next_n > 0) {
        CUDA_CHECK(cudaMemcpyAsync(g_next.data(), d_next, g_next.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    }

    rc = rgsafemath_cuda_gth_solve_batched_f64(
        d_low, d_piv, d_b_fwd, d_status, p, m, rhs_cols, p, batch, 0, coalesced_soa, stream);
    CHECK(rc == 0);
    rc = rgsafemath_cuda_gth_solve_batched_f64(
        d_low, d_piv, d_b_adj, d_status, p, m, rhs_cols, p, batch, 1, coalesced_soa, stream);
    CHECK(rc == 0);

    CUDA_CHECK(cudaMemcpyAsync(g_fwd.data(), d_b_fwd, g_fwd.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(g_adj.data(), d_b_adj, g_adj.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t lane = 0; lane < batch; ++lane) {
        CHECK(h_status[lane] == RGSAFEMATH_GPU_GTH_OK);
    }

    // Spot-check first 8 lanes and last lane against CPU `rgsafemath_gth_eliminate_front`.
    for (int64_t lane = 0; lane < batch; ++lane) {
        if (lane >= 8 && lane + 1 < batch) continue;
        std::vector<double> c_low(low_n), c_up(up_n), c_piv(p), c_next(next_n);
        for (int64_t i = 0; i < low_n; ++i) c_low[i] = h_low[idx_of(lane, i, low_n)];
        for (int64_t i = 0; i < up_n; ++i) c_up[i] = h_up[idx_of(lane, i, up_n)];
        CHECK(rgsafemath_gth_eliminate_front(
                  c_low.data(), c_up.data(), p, c, cols, out_cols,
                  c_piv.data(), next_n ? c_next.data() : nullptr, 0.0) == RGSAFEMATH_OK);

        std::vector<double> gp(p), gn(next_n);
        for (int64_t i = 0; i < p; ++i) gp[i] = g_piv[idx_of(lane, i, p)];
        for (int64_t i = 0; i < next_n; ++i) gn[i] = g_next[idx_of(lane, i, next_n)];
        CHECK(max_rel_diff(gp, c_piv) < 1e-11);
        if (next_n > 0) CHECK(max_rel_diff(gn, c_next) < 1e-11);

        std::vector<double> c_fwd(p * rhs_cols), c_adj(p * rhs_cols), gf(p * rhs_cols), ga(p * rhs_cols);
        for (int64_t i = 0; i < p * rhs_cols; ++i) {
            c_fwd[i] = h_rhs[idx_of(lane, i, p * rhs_cols)];
            c_adj[i] = c_fwd[i];
            gf[i] = g_fwd[idx_of(lane, i, p * rhs_cols)];
            ga[i] = g_adj[idx_of(lane, i, p * rhs_cols)];
        }
        CHECK(rgsafemath_gth_solve_cm(c_low.data(), p, m, c_piv.data(), c_fwd.data(), rhs_cols, p, 0) == RGSAFEMATH_OK);
        CHECK(rgsafemath_gth_solve_cm(c_low.data(), p, m, c_piv.data(), c_adj.data(), rhs_cols, p, 1) == RGSAFEMATH_OK);
        CHECK(max_rel_diff(gf, c_fwd) < 1e-11);
        CHECK(max_rel_diff(ga, c_adj) < 1e-11);
    }

    CUDA_CHECK(cudaFree(d_low));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_piv));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_b_fwd));
    CUDA_CHECK(cudaFree(d_b_adj));
    CUDA_CHECK(cudaFree(d_status));
}

static void test_batched_sym(cudaStream_t stream, int64_t p, int64_t c, int64_t out_cols, int64_t rhs_cols, int64_t batch, int coalesced_soa) {
    SplitMix64 rng(0xFEEDFACE01020304ULL ^ static_cast<uint64_t>(batch * 19 + coalesced_soa * 43));
    int64_t m = p + c;
    int64_t cols = out_cols + rhs_cols;
    int64_t low_n = m * p;
    int64_t up_n = p * cols;
    int64_t nlow_n = c * c;
    int64_t nup_n = c * cols;

    std::vector<double> h_low(batch * low_n, 0.0);
    std::vector<double> h_up(batch * up_n, 0.0);
    std::vector<double> h_rhs(batch * p * rhs_cols, 0.0);

    auto idx_of = [&](int64_t lane, int64_t elem, int64_t per_front) -> size_t {
        return coalesced_soa ? static_cast<size_t>(elem * batch + lane)
                             : static_cast<size_t>(lane * per_front + elem);
    };

    for (int64_t lane = 0; lane < batch; ++lane) {
        for (int64_t j = 0; j < p; ++j) {
            for (int64_t i = j + 1; i < m; ++i) {
                h_low[idx_of(lane, j * m + i, low_n)] = rng.stiff_rate(120.0);
            }
        }
        for (int64_t q = 0; q < out_cols; ++q) {
            for (int64_t i = 0; i < p; ++i) {
                double v = (q + 1 == out_cols) ? (rng.stiff_rate(60.0, 0.0) + 1e-80) : rng.stiff_rate(100.0);
                h_up[idx_of(lane, q * p + i, up_n)] = v;
            }
        }
        for (int64_t r = 0; r < rhs_cols; ++r) {
            for (int64_t i = 0; i < p; ++i) {
                double v = 0.25 + rng.unit();
                h_up[idx_of(lane, (out_cols + r) * p + i, up_n)] = v;
                h_rhs[idx_of(lane, r * p + i, p * rhs_cols)] = v;
            }
        }
    }

    double *d_low = nullptr, *d_up = nullptr, *d_piv = nullptr, *d_nlow = nullptr, *d_nup = nullptr;
    double *d_out = nullptr, *d_w = nullptr, *d_b = nullptr;
    int *d_status = nullptr;
    CUDA_CHECK(cudaMalloc(&d_low, h_low.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_piv, batch * p * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_nlow, std::max<size_t>(1, batch * nlow_n) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_nup, std::max<size_t>(1, batch * nup_n) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, batch * p * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_w, batch * p * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b, h_rhs.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_status, batch * sizeof(int)));

    CUDA_CHECK(cudaMemcpyAsync(d_low, h_low.data(), h_low.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b, h_rhs.data(), h_rhs.size() * sizeof(double), cudaMemcpyHostToDevice, stream));

    int rc = rgsafemath_cuda_gth_sym_elim_batched_f64(
        d_low, d_up, d_piv, d_nlow, d_nup, d_out, d_w, d_status,
        p, c, cols, out_cols, batch, coalesced_soa, 0.0, stream);
    CHECK(rc == 0);
    rc = rgsafemath_cuda_gth_sym_solve_batched_f64(
        d_low, d_piv, d_b, d_status, p, m, rhs_cols, p, batch, coalesced_soa, stream);
    CHECK(rc == 0);

    std::vector<int> h_status(batch, -1);
    std::vector<double> g_piv(batch * p), g_nlow(batch * nlow_n), g_nup(batch * nup_n), g_b(h_rhs.size());
    CUDA_CHECK(cudaMemcpyAsync(h_status.data(), d_status, batch * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(g_piv.data(), d_piv, g_piv.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    if (nlow_n > 0) CUDA_CHECK(cudaMemcpyAsync(g_nlow.data(), d_nlow, g_nlow.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    if (nup_n > 0) CUDA_CHECK(cudaMemcpyAsync(g_nup.data(), d_nup, g_nup.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(g_b.data(), d_b, g_b.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t lane = 0; lane < batch; ++lane) CHECK(h_status[lane] == RGSAFEMATH_GPU_GTH_OK);

    for (int64_t lane = 0; lane < batch; ++lane) {
        if (lane >= 8 && lane + 1 < batch) continue;
        std::vector<double> c_low(low_n), c_up(up_n), c_piv(p), c_nlow(nlow_n), c_nup(nup_n);
        for (int64_t i = 0; i < low_n; ++i) c_low[i] = h_low[idx_of(lane, i, low_n)];
        for (int64_t i = 0; i < up_n; ++i) c_up[i] = h_up[idx_of(lane, i, up_n)];
        CHECK(rgsafemath_gth_sym_eliminate_front(
                  c_low.data(), c_up.data(), p, c, cols, out_cols, c_piv.data(),
                  nlow_n ? c_nlow.data() : nullptr, nup_n ? c_nup.data() : nullptr, 0.0) == RGSAFEMATH_OK);

        std::vector<double> gp(p), gn(nlow_n), gu(nup_n), gb(p * rhs_cols), cb(p * rhs_cols);
        for (int64_t i = 0; i < p; ++i) gp[i] = g_piv[idx_of(lane, i, p)];
        for (int64_t i = 0; i < nlow_n; ++i) gn[i] = g_nlow[idx_of(lane, i, nlow_n)];
        for (int64_t i = 0; i < nup_n; ++i) gu[i] = g_nup[idx_of(lane, i, nup_n)];
        for (int64_t i = 0; i < p * rhs_cols; ++i) {
            cb[i] = h_rhs[idx_of(lane, i, p * rhs_cols)];
            gb[i] = g_b[idx_of(lane, i, p * rhs_cols)];
        }
        CHECK(rgsafemath_gth_sym_solve_cm(c_low.data(), p, m, c_piv.data(), cb.data(), rhs_cols, p) == RGSAFEMATH_OK);
        CHECK(max_rel_diff(gp, c_piv) < 1e-11);
        if (nlow_n > 0) CHECK(max_rel_diff(gn, c_nlow) < 1e-11);
        if (nup_n > 0) CHECK(max_rel_diff(gu, c_nup) < 1e-11);
        CHECK(max_rel_diff(gb, cb) < 1e-11);
    }

    CUDA_CHECK(cudaFree(d_low));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_piv));
    CUDA_CHECK(cudaFree(d_nlow));
    CUDA_CHECK(cudaFree(d_nup));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_status));
}

static void test_large_front_cublas(cublasHandle_t handle, cudaStream_t stream, int64_t p, int64_t c, int64_t out_cols, int64_t rhs_cols, bool symmetric) {
    SplitMix64 rng(0xCAFEBABE00112233ULL ^ static_cast<uint64_t>(p * 13 + c * 7 + (symmetric ? 1 : 0)));
    int64_t m = p + c;
    int64_t cols = out_cols + rhs_cols;

    std::vector<double> h_low(m * p, 0.0);
    std::vector<double> h_up(p * cols, 0.0);
    for (int64_t j = 0; j < p; ++j) {
        int64_t i0 = symmetric ? (j + 1) : 0;
        for (int64_t i = i0; i < m; ++i) {
            if (i != j) h_low[j * m + i] = rng.stiff_rate(120.0);
        }
    }
    for (int64_t q = 0; q < out_cols; ++q) {
        for (int64_t i = 0; i < p; ++i) {
            h_up[q * p + i] = (q + 1 == out_cols) ? (rng.stiff_rate(60.0, 0.0) + 1e-80) : rng.stiff_rate(100.0);
        }
    }
    for (int64_t r = 0; r < rhs_cols; ++r) {
        for (int64_t i = 0; i < p; ++i) {
            h_up[(out_cols + r) * p + i] = symmetric ? (0.5 + rng.unit()) : ((rng.unit() - 0.5) * 6.0);
        }
    }

    std::vector<double> c_low = h_low;
    std::vector<double> c_up = h_up;
    std::vector<double> c_piv(p, 0.0);
    std::vector<double> c_next(c * cols, 0.0);
    std::vector<double> c_nlow(c * c, 0.0);

    if (!symmetric) {
        CHECK(rgsafemath_gth_eliminate_front(
                  c_low.data(), c_up.data(), p, c, cols, out_cols, c_piv.data(),
                  c * cols ? c_next.data() : nullptr, 0.0) == RGSAFEMATH_OK);
    } else {
        CHECK(rgsafemath_gth_sym_eliminate_front(
                  c_low.data(), c_up.data(), p, c, cols, out_cols, c_piv.data(),
                  c * c ? c_nlow.data() : nullptr, c * cols ? c_next.data() : nullptr, 0.0) == RGSAFEMATH_OK);
    }

    size_t scratch_n = rgsafemath_cuda_gth_front_scratch_doubles(p, c, symmetric ? 1 : 0);
    double *d_low = nullptr, *d_up = nullptr, *d_piv = nullptr, *d_next = nullptr, *d_nlow = nullptr, *d_scratch = nullptr;
    int *d_status = nullptr;
    CUDA_CHECK(cudaMalloc(&d_low, h_low.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_up, std::max<size_t>(1, h_up.size()) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_piv, p * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_next, std::max<size_t>(1, c * cols) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_nlow, std::max<size_t>(1, c * c) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_scratch, std::max<size_t>(1, scratch_n) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_status, sizeof(int)));

    CUDA_CHECK(cudaMemcpyAsync(d_low, h_low.data(), h_low.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    if (!h_up.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    }

    int rc = 0;
    if (!symmetric) {
        rc = rgsafemath_cuda_gth_elim_front_cublas_f64(
            handle, d_low, d_up, d_piv, d_next, d_scratch, d_status, p, c, cols, out_cols, 0.0, stream);
    } else {
        rc = rgsafemath_cuda_gth_sym_elim_front_cublas_f64(
            handle, d_low, d_up, d_piv, d_nlow, d_next, d_scratch, d_status, p, c, cols, out_cols, 0.0, stream);
    }
    CHECK(rc == 0);

    int h_status = -1;
    std::vector<double> g_piv(p), g_up(h_up.size()), g_next(c * cols), g_nlow(c * c);
    CUDA_CHECK(cudaMemcpyAsync(&h_status, d_status, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(g_piv.data(), d_piv, p * sizeof(double), cudaMemcpyDeviceToHost, stream));
    if (!g_up.empty()) CUDA_CHECK(cudaMemcpyAsync(g_up.data(), d_up, g_up.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    if (!g_next.empty()) CUDA_CHECK(cudaMemcpyAsync(g_next.data(), d_next, g_next.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    if (symmetric && !g_nlow.empty()) CUDA_CHECK(cudaMemcpyAsync(g_nlow.data(), d_nlow, g_nlow.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CHECK(h_status == RGSAFEMATH_GPU_GTH_OK);
    double r_piv = max_rel_diff(g_piv, c_piv);
    double r_up = g_up.empty() ? 0.0 : max_rel_diff(g_up, c_up);
    double r_next = g_next.empty() ? 0.0 : max_rel_diff(g_next, c_next);
    double r_nlow = (symmetric && !g_nlow.empty()) ? max_rel_diff(g_nlow, c_nlow) : 0.0;
    printf("cuBLAS %s (p=%lld, c=%lld, cols=%lld): rel piv=%.3e up=%.3e next=%.3e nlow=%.3e\n",
           symmetric ? "sym" : "nonsym", (long long)p, (long long)c, (long long)cols,
           r_piv, r_up, r_next, r_nlow);
    CHECK(r_piv < 1e-11);
    CHECK(r_up < 1e-11);
    CHECK(r_next < 1e-11);
    CHECK(r_nlow < 1e-11);

    CUDA_CHECK(cudaFree(d_low));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_piv));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_nlow));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_status));
}

static void test_csr_dot2_bit_parity(cudaStream_t stream) {
    SplitMix64 rng(0xABCDEF0123456789ULL);
    const size_t n = 128;
    const size_t k = 5;
    std::vector<size_t> indptr(n + 1, 0);
    std::vector<size_t> indices;
    std::vector<double> data;
    for (size_t i = 0; i < n; ++i) {
        indptr[i] = indices.size();
        for (size_t j = 0; j < n; ++j) {
            if (i == j || (rng.next() % 11 == 0)) {
                indices.push_back(j);
                double v = (i == j) ? (1e8 + rng.unit()) : ((rng.unit() - 0.5) * 1e6);
                data.push_back(v);
            }
        }
    }
    indptr[n] = indices.size();

    std::vector<double> x(n * k), b(n * k), c_r(n * k), c_abs(n * k);
    for (size_t i = 0; i < n * k; ++i) {
        x[i] = (rng.unit() - 0.5) * 1e-3;
        b[i] = (rng.unit() - 0.5) * 1e5;
    }
    CHECK(rgsafemath_csr_dot2_residual(
              indptr.data(), indices.data(), data.data(), data.size(),
              x.data(), b.data(), n, n, k, c_r.data(), c_abs.data()) == RGSAFEMATH_OK);

    std::vector<uint64_t> rp64(indptr.begin(), indptr.end());
    std::vector<uint64_t> rc64(indices.begin(), indices.end());
    uint64_t *d_rp = nullptr, *d_rc = nullptr;
    double *d_val = nullptr, *d_x = nullptr, *d_b = nullptr, *d_r = nullptr, *d_abs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rp, rp64.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_rc, rc64.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_val, data.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_x, x.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b, b.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r, c_r.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_abs, c_abs.size() * sizeof(double)));

    CUDA_CHECK(cudaMemcpyAsync(d_rp, rp64.data(), rp64.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_rc, rc64.data(), rc64.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_val, data.data(), data.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice, stream));

    CHECK(rgsafemath_cuda_csr_dot2_residual_f64(d_rp, d_rc, d_val, d_x, d_b, d_r, n, k, stream) == 0);
    CHECK(rgsafemath_cuda_csr_abs_times_f64(d_rp, d_rc, d_val, d_x, d_abs, n, k, stream) == 0);

    std::vector<double> g_r(n * k), g_abs(n * k);
    CUDA_CHECK(cudaMemcpyAsync(g_r.data(), d_r, g_r.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(g_abs.data(), d_abs, g_abs.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (size_t i = 0; i < n * k; ++i) {
        uint64_t cb = 0, gb = 0;
        std::memcpy(&cb, &c_r[i], sizeof(double));
        std::memcpy(&gb, &g_r[i], sizeof(double));
        CHECK(cb == gb);
        std::memcpy(&cb, &c_abs[i], sizeof(double));
        std::memcpy(&gb, &g_abs[i], sizeof(double));
        CHECK(cb == gb);
    }
    printf("CSR Dot2 residual & |A||x|: 0-bit identical to CPU across %zu entries!\n", n * k);

    CUDA_CHECK(cudaFree(d_rp));
    CUDA_CHECK(cudaFree(d_rc));
    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_r));
    CUDA_CHECK(cudaFree(d_abs));
}

static void test_error_status_propagation(cublasHandle_t handle, cudaStream_t stream) {
    // 1. Batched nonsym: lane 0 OK, lane 1 negative rate, lane 2 zero pivot.
    const int64_t p = 2, c = 0, cols = 1, out_cols = 1, batch = 3;
    std::vector<double> h_low(batch * p * p, 0.0);
    std::vector<double> h_up(batch * p * cols, 0.0);
    // Lane 0: valid 2x2
    h_low[0 * 4 + 1] = 1.0;
    h_low[0 * 4 + 2] = 2.0;
    h_up[0 * 2 + 0] = 0.5;
    h_up[0 * 2 + 1] = 0.5;
    // Lane 1: negative rate
    h_low[1 * 4 + 1] = -0.25;
    h_up[1 * 2 + 0] = 1.0;
    h_up[1 * 2 + 1] = 1.0;
    // Lane 2: all-zero row 0 -> zero pivot
    h_up[2 * 2 + 1] = 1.0;

    double *d_low = nullptr, *d_up = nullptr, *d_piv = nullptr, *d_out = nullptr, *d_scratch = nullptr;
    int *d_status = nullptr;
    CUDA_CHECK(cudaMalloc(&d_low, h_low.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_piv, batch * p * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, batch * p * sizeof(double)));
    size_t sn = rgsafemath_cuda_gth_front_scratch_doubles(p, c, 0);
    CUDA_CHECK(cudaMalloc(&d_scratch, sn * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_status, batch * sizeof(int)));

    CUDA_CHECK(cudaMemcpyAsync(d_low, h_low.data(), h_low.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CHECK(rgsafemath_cuda_gth_elim_batched_f64(
              d_low, d_up, d_piv, nullptr, d_out, d_status, p, c, cols, out_cols, batch, 0, 0.0, stream) == 0);
    std::vector<int> h_st(batch, -1);
    CUDA_CHECK(cudaMemcpyAsync(h_st.data(), d_status, batch * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(h_st[0] == RGSAFEMATH_GPU_GTH_OK);
    CHECK(h_st[1] == RGSAFEMATH_GPU_GTH_NEGATIVE);
    CHECK(h_st[2] == RGSAFEMATH_GPU_GTH_PIVOT_SMALL);

    // 2. Large cuBLAS front: negative input sets device status without host sync.
    CUDA_CHECK(cudaMemcpyAsync(d_low, h_low.data() + 4, 4 * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_up, h_up.data() + 2, 2 * sizeof(double), cudaMemcpyHostToDevice, stream));
    CHECK(rgsafemath_cuda_gth_elim_front_cublas_f64(
              handle, d_low, d_up, d_piv, nullptr, d_scratch, d_status, p, c, cols, out_cols, 0.0, stream) == 0);
    int st_one = -1;
    CUDA_CHECK(cudaMemcpyAsync(&st_one, d_status, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(st_one == RGSAFEMATH_GPU_GTH_NEGATIVE);
    printf("GPU GTH device-resident error status propagation: PASSED\n");

    CUDA_CHECK(cudaFree(d_low));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_piv));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_status));
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));

    for (int soa : {0, 1}) {
        test_batched_nonsym(stream, 8, 4, 2, 3, 64, soa);
        test_batched_nonsym(stream, 12, 6, 2, 2, 1024, soa);
        test_batched_sym(stream, 8, 4, 2, 3, 64, soa);
        test_batched_sym(stream, 12, 6, 2, 2, 1024, soa);
    }
    printf("Batched nonsym & sym GTH + Dot2 solves (64 & 1024 lanes, AoS & SoA): PASSED\n");

    test_large_front_cublas(handle, stream, 32, 16, 2, 4, false);
    test_large_front_cublas(handle, stream, 129, 45, 3, 5, false);
    test_large_front_cublas(handle, stream, 256, 64, 2, 4, false);
    test_large_front_cublas(handle, stream, 32, 16, 2, 4, true);
    test_large_front_cublas(handle, stream, 129, 45, 3, 5, true);
    test_large_front_cublas(handle, stream, 256, 64, 2, 4, true);

    test_csr_dot2_bit_parity(stream);
    test_error_status_propagation(handle, stream);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("=== ALL GPU GTH TESTS PASSED ===\n");
    return 0;
}

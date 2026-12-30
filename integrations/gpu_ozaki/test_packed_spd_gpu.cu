// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Standalone CUDA bit-exactness verification for row-major packed Cholesky,
// in-place contiguous-tail rank-b bordering, and compensated Dot2 packed TRSM
// against the host `rgsafemath` C ABI.
//
// Build on a CUDA host:
//   nvcc -O3 -std=c++17 --fmad=false -Iinclude -Iintegrations/gpu_ozaki \
//     integrations/gpu_ozaki/rgsafemath_packed_spd_gpu.cu \
//     integrations/gpu_ozaki/test_packed_spd_gpu.cu \
//     target/release/librgsafemath.a -lm -ldl -lpthread -o test_packed_spd_gpu

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "rgsafemath.h"
#include "rgsafemath_packed_spd_gpu.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e,           \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                \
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
    double signed_unit() {
        return static_cast<double>(next() >> 11) * (1.0 / 4503599627370496.0) - 1.0;
    }
};

static inline uint64_t f64_bits(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static std::vector<double> make_spd_packed(SplitMix64 &rng, size_t n) {
    std::vector<double> g(n * n);
    for (double &v : g) {
        v = rng.signed_unit();
    }
    size_t plen = n * (n + 1) / 2;
    std::vector<double> packed(plen, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = (i == j) ? 1.0 : 0.0;
            for (size_t k = 0; k < n; ++k) {
                s += g[i * n + k] * g[j * n + k];
            }
            packed[i * (i + 1) / 2 + j] = s;
        }
    }
    return packed;
}

static void verify_bit_exact(
    const std::vector<double> &got, const std::vector<double> &want, const char *label) {
    CHECK(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i) {
        if (f64_bits(got[i]) != f64_bits(want[i])) {
            fprintf(
                stderr,
                "BIT MISMATCH in %s at %zu: gpu=%.17g (0x%016llx) vs cpu=%.17g (0x%016llx)\n",
                label,
                i,
                got[i],
                (unsigned long long)f64_bits(got[i]),
                want[i],
                (unsigned long long)f64_bits(want[i]));
            exit(1);
        }
    }
}

static void test_full_border_and_solve(cudaStream_t stream, size_t n0, const std::vector<size_t> &steps, double shift) {
    SplitMix64 rng(0xCAFEBABE12345678ULL ^ (n0 * 131 + steps.size() * 17));
    size_t total = n0;
    for (size_t b : steps) {
        total += b;
    }
    std::vector<double> a_packed = make_spd_packed(rng, total);
    size_t total_len = a_packed.size();

    // Host reference factor via incremental bordering + full factor check.
    size_t n0_len = n0 * (n0 + 1) / 2;
    rgsafemath_spd_factor *cpu_full = nullptr;
    CHECK(rgsafemath_spd_factor_new_packed(
              a_packed.data(), total, &shift, 1, &cpu_full, nullptr, nullptr) == RGSAFEMATH_OK);
    std::vector<double> cpu_l(total_len);
    CHECK(rgsafemath_spd_factor_lower_packed(cpu_full, cpu_l.data()) == RGSAFEMATH_OK);

    // GPU incremental bordering into one pre-allocated packed buffer.
    double *d_l = nullptr;
    int *d_status = nullptr;
    int64_t *d_fail_col = nullptr;
    double *d_fail_val = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l, total_len * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_status, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_fail_col, sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_fail_val, sizeof(double)));

    if (n0_len > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_l, a_packed.data(), n0_len * sizeof(double), cudaMemcpyHostToDevice, stream));
    }
    CHECK(rgsafemath_cuda_packed_spd_factor_f64(
              d_l, d_status, d_fail_col, d_fail_val, static_cast<int64_t>(n0), shift, stream) == 0);

    size_t cur_n = n0;
    for (size_t b : steps) {
        size_t old_len = cur_n * (cur_n + 1) / 2;
        size_t new_n = cur_n + b;
        size_t new_len = new_n * (new_n + 1) / 2;
        size_t tail_len = new_len - old_len;
        if (tail_len > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_l + old_len,
                a_packed.data() + old_len,
                tail_len * sizeof(double),
                cudaMemcpyHostToDevice,
                stream));
        }
        CHECK(rgsafemath_cuda_packed_spd_border_f64(
                  d_l,
                  d_status,
                  d_fail_col,
                  d_fail_val,
                  static_cast<int64_t>(cur_n),
                  static_cast<int64_t>(b),
                  shift,
                  stream) == 0);
        cur_n = new_n;
    }

    int h_status = -1;
    std::vector<double> gpu_l(total_len);
    CUDA_CHECK(cudaMemcpyAsync(&h_status, d_status, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(
        gpu_l.data(), d_l, total_len * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CHECK(h_status == RGSAFEMATH_GPU_PACKED_SPD_OK);
    verify_bit_exact(gpu_l, cpu_l, "packed Cholesky + bordering");

    // Verify forward, backward, and full solve in both RowMajor and ColMajor.
    const size_t nrhs = 11;
    std::vector<double> rhs(total * nrhs);
    for (double &v : rhs) {
        v = rng.signed_unit();
    }
    double *d_x = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, rhs.size() * sizeof(double)));

    for (int order : {RGSAFEMATH_ORDER_ROW_MAJOR, RGSAFEMATH_ORDER_COL_MAJOR}) {
        std::vector<double> cpu_fwd(rhs.size()), cpu_bwd(rhs.size()), cpu_sol(rhs.size());
        CHECK(rgsafemath_spd_factor_forward(cpu_full, rhs.data(), cpu_fwd.data(), nrhs, order) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_backward(cpu_full, rhs.data(), cpu_bwd.data(), nrhs, order) ==
              RGSAFEMATH_OK);
        CHECK(rgsafemath_spd_factor_solve(cpu_full, rhs.data(), cpu_sol.data(), nrhs, order) ==
              RGSAFEMATH_OK);

        std::vector<double> gpu_out(rhs.size());
        // Forward
        CUDA_CHECK(cudaMemcpyAsync(
            d_x, rhs.data(), rhs.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CHECK(rgsafemath_cuda_packed_trsm_dot2_f64(
                  0, d_l, d_x, d_status, static_cast<int64_t>(total), static_cast<int64_t>(nrhs), order, stream) == 0);
        CUDA_CHECK(cudaMemcpyAsync(&h_status, d_status, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            gpu_out.data(), d_x, rhs.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(h_status == RGSAFEMATH_GPU_PACKED_SPD_OK);
        verify_bit_exact(gpu_out, cpu_fwd, "packed TRSM forward");

        // Backward
        CUDA_CHECK(cudaMemcpyAsync(
            d_x, rhs.data(), rhs.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CHECK(rgsafemath_cuda_packed_trsm_dot2_f64(
                  1, d_l, d_x, d_status, static_cast<int64_t>(total), static_cast<int64_t>(nrhs), order, stream) == 0);
        CUDA_CHECK(cudaMemcpyAsync(&h_status, d_status, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            gpu_out.data(), d_x, rhs.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(h_status == RGSAFEMATH_GPU_PACKED_SPD_OK);
        verify_bit_exact(gpu_out, cpu_bwd, "packed TRSM backward");

        // Full solve
        CUDA_CHECK(cudaMemcpyAsync(
            d_x, rhs.data(), rhs.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CHECK(rgsafemath_cuda_packed_spd_solve_f64(
                  d_l, d_x, d_status, static_cast<int64_t>(total), static_cast<int64_t>(nrhs), order, stream) == 0);
        CUDA_CHECK(cudaMemcpyAsync(&h_status, d_status, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            gpu_out.data(), d_x, rhs.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(h_status == RGSAFEMATH_GPU_PACKED_SPD_OK);
        verify_bit_exact(gpu_out, cpu_sol, "packed SPD solve");
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_l));
    CUDA_CHECK(cudaFree(d_status));
    CUDA_CHECK(cudaFree(d_fail_col));
    CUDA_CHECK(cudaFree(d_fail_val));
    rgsafemath_spd_factor_free(cpu_full);
}

static void test_pivot_failure(cudaStream_t stream) {
    // 3x3 singular matrix: [[1, 1, 0], [1, 1, 0], [0, 0, 2]] -> fails at col 1 with pivot 0.0.
    double h_a[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 2.0};
    double *d_l = nullptr;
    int *d_status = nullptr;
    int64_t *d_fail_col = nullptr;
    double *d_fail_val = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l, sizeof(h_a)));
    CUDA_CHECK(cudaMalloc(&d_status, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_fail_col, sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_fail_val, sizeof(double)));
    CUDA_CHECK(cudaMemcpyAsync(d_l, h_a, sizeof(h_a), cudaMemcpyHostToDevice, stream));
    CHECK(rgsafemath_cuda_packed_spd_factor_f64(
              d_l, d_status, d_fail_col, d_fail_val, 3, 0.0, stream) == 0);
    int h_status = -1;
    int64_t h_col = -1;
    double h_val = 99.0;
    CUDA_CHECK(cudaMemcpyAsync(&h_status, d_status, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_col, d_fail_col, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_val, d_fail_val, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(h_status == RGSAFEMATH_GPU_PACKED_SPD_PIVOT);
    CHECK(h_col == 1 && h_val == 0.0);

    CUDA_CHECK(cudaFree(d_l));
    CUDA_CHECK(cudaFree(d_status));
    CUDA_CHECK(cudaFree(d_fail_col));
    CUDA_CHECK(cudaFree(d_fail_val));
}

int main() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_full_border_and_solve(stream, 13, {1, 3, 7, 16, 41}, 0.0);
    test_full_border_and_solve(stream, 0, {5, 19, 64, 71}, 1e-6);
    test_full_border_and_solve(stream, 80, {65}, 0.0);
    test_pivot_failure(stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("test_packed_spd_gpu: ALL BIT-EXACT CHECKS PASSED\n");
    return 0;
}

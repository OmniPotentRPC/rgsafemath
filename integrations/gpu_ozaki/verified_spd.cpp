// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// A device factor is a preconditioner for the proof. Keep it resident
// across calls to POTRS. Only the original A, B and the retained terms
// of the candidate solution enter the rounding check.
#include <rgsafemath_solve.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <rocsolver/rocsolver.h>
#else
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#endif

namespace {
template<class Status>
void check(Status status, const char* operation) {
    if (static_cast<int>(status) != 0)
        throw std::runtime_error(operation);
}

struct Handle {
#if defined(__HIP_PLATFORM_AMD__)
    rocblas_handle raw{};
    Handle() { check(rocblas_create_handle(&raw), "rocblas_create_handle"); }
    ~Handle() { rocblas_destroy_handle(raw); }
#else
    cusolverDnHandle_t raw{};
    Handle() { check(cusolverDnCreate(&raw), "cusolverDnCreate"); }
    ~Handle() { cusolverDnDestroy(raw); }
#endif
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

template<class T>
struct Device {
    T* data{};
    std::size_t bytes;
    explicit Device(std::size_t n) : bytes(n * sizeof(T)) {
#if defined(__HIP_PLATFORM_AMD__)
        check(hipMalloc(reinterpret_cast<void**>(&data), bytes), "hipMalloc");
#else
        check(cudaMalloc(reinterpret_cast<void**>(&data), bytes), "cudaMalloc");
#endif
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
#if defined(__HIP_PLATFORM_AMD__)
        hipFree(data);
#else
        cudaFree(data);
#endif
    }
    void put(const T* x) {
#if defined(__HIP_PLATFORM_AMD__)
        check(hipMemcpy(data, x, bytes, hipMemcpyHostToDevice), "HIP input");
#else
        check(cudaMemcpy(data, x, bytes, cudaMemcpyHostToDevice), "CUDA input");
#endif
    }
    void get(T* x) {
#if defined(__HIP_PLATFORM_AMD__)
        check(hipMemcpy(x, data, bytes, hipMemcpyDeviceToHost), "HIP output");
#else
        check(cudaMemcpy(x, data, bytes, cudaMemcpyDeviceToHost), "CUDA output");
#endif
    }
};

struct Factor {
    Handle& handle;
    int n, columns;
    Device<double> a, b;
    Device<int> info{1};
    Factor(Handle& h, int order, int count, const std::vector<double>& input)
        : handle(h), n(order), columns(count), a(input.size()),
          b(static_cast<std::size_t>(n) * columns) {
        a.put(input.data());
#if defined(__HIP_PLATFORM_AMD__)
        check(rocsolver_dpotrf(handle.raw, rocblas_fill_lower, n, a.data, n,
                               info.data), "rocsolver_dpotrf");
#else
        int length = 0;
        check(cusolverDnDpotrf_bufferSize(handle.raw, CUBLAS_FILL_MODE_LOWER, n,
                                          a.data, n, &length), "POTRF workspace");
        if (length < 0) throw std::runtime_error("negative POTRF workspace");
        Device<double> work(std::max(length, 1));
        check(cusolverDnDpotrf(handle.raw, CUBLAS_FILL_MODE_LOWER, n, a.data,
                               n, work.data, length, info.data), "cusolverDnDpotrf");
#endif
        int value = -1;
        info.get(&value);
        if (value != 0) throw std::runtime_error("POTRF info");
    }
    bool operator()(std::span<double> x) {
        if (x.size_bytes() != b.bytes) return false;
        b.put(x.data());
#if defined(__HIP_PLATFORM_AMD__)
        check(rocsolver_dpotrs(handle.raw, rocblas_fill_lower, n, columns,
                               a.data, n, b.data, n), "rocsolver_dpotrs");
#else
        check(cusolverDnDpotrs(handle.raw, CUBLAS_FILL_MODE_LOWER, n, columns,
                               a.data, n, b.data, n, info.data), "cusolverDnDpotrs");
        int value = -1;
        info.get(&value);
        if (value != 0) return false;
#endif
        b.get(x.data());
        return true;
    }
};

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Dyadic rank-one updates give a dense problem with an independent
// rational oracle for every entry, even when the matrix is large.
void run(Handle& handle, int n, int denominator, std::mt19937& random) {
    constexpr int columns = 4;
    std::vector<double> u(n), a(static_cast<std::size_t>(n) * n), b(n * columns);
    for (auto& v : u)
        v = (static_cast<int>(random() % 17) - 8) / static_cast<double>(denominator);
    for (auto& v : b)
        v = (static_cast<int>(random() % 131071) - 65535) * 0x1p-11;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            a[static_cast<std::size_t>(j) * n + i] = u[i] * u[j] + (i == j);
    auto start = Clock::now();
    Factor factor(handle, n, columns, a);
    const double factor_s = elapsed(start);
    auto vendor = b;
    if (!factor(vendor)) throw std::runtime_error("POTRS info");
    std::vector<double> rounded(b.size()), first;
    for (int sample = 0; sample < 5; ++sample) {
        double direct_s = 0.0, certified_s = 0.0;
        for (int phase = 0; phase < 2; ++phase) {
            if ((phase + sample) % 2 == 0) {
                auto x = b;
                start = Clock::now();
                if (!factor(x)) throw std::runtime_error("POTRS info");
                direct_s = elapsed(start);
            } else {
                start = Clock::now();
                auto status = rgsafemath::rounded_spd_solve_cm(a, n, b, rounded, factor);
                certified_s = elapsed(start);
                if (status != rgsafemath::SolveStatus::certified)
                    throw std::runtime_error("rounding is unproved");
                if (sample == 0) first = rounded;
                else if (std::memcmp(first.data(), rounded.data(), b.size() * sizeof(double)))
                    throw std::runtime_error("certified result changed between repetitions");
            }
        }
        std::fprintf(stderr, "sample,%d,%d,%d,%.12g,%.12g,%.12g\n", n,
                     denominator, sample, factor_s, direct_s, certified_s);
    }
    for (int col = 0; col < columns; ++col)
        for (int i = 0; i < n; ++i) {
            const int k = n * col + i;
            std::printf("%d,%d,%d,%d,%a,%a,%a,%a\n", n, denominator, col, i,
                        u[i], b[k], vendor[k], rounded[k]);
        }
}
}  // namespace

int main() {
    try {
        Handle handle;
        std::mt19937 random(1789);
        std::puts("order,denominator,rhs,row,u,b,vendor,certified");
        for (const int n : {32, 128, 512, 1024})
            for (const int denominator : {512, 16})
                run(handle, n, denominator, random);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}

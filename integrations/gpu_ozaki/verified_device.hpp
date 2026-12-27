// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#pragma once

#include <cstddef>
#include <stdexcept>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <rocsolver/rocsolver.h>
#else
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#endif

namespace verified_device {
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
}  // namespace verified_device

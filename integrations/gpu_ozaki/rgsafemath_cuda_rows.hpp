// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Host launches for the means and row reductions of rgsafemath_core::device.
// The arithmetic is the Rust code of the CPU kernels, compiled to PTX. Launches
// stay on the caller stream: no device synchronize and no cudaMemcpy.
//
// rgsafemath_cuda_ops.cu includes this file when rgsafemath_fold_ptx.h is on the
// include path. `python scripts/native_build.py DIR` writes that header.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>

#include "rgsafemath_fold_ptx.h"

namespace rgsafemath_rows {
namespace {

std::mutex g_module_mu;
CUmodule g_module = nullptr;
int g_module_ready = 0;
int g_module_ok = 0;

void ensure_stack() {
    static int ready = 0;
    if (ready) {
        return;
    }
    cudaDeviceSetLimit(cudaLimitStackSize, 64 * 1024);
    ready = 1;
}

CUfunction function_for(const char* name) {
    std::lock_guard<std::mutex> guard(g_module_mu);
    if (!g_module_ready) {
        g_module_ok = cuInit(0) == CUDA_SUCCESS && cuModuleLoadData(&g_module, rgsafemath_fold_ptx) == CUDA_SUCCESS;
        g_module_ready = 1;
    }
    if (!g_module_ok) {
        return nullptr;
    }
    CUfunction function = nullptr;
    if (cuModuleGetFunction(&function, g_module, name) != CUDA_SUCCESS) {
        return nullptr;
    }
    return function;
}

int launch(const char* name, void** args, unsigned grid, unsigned block, void* stream_ptr) {
    ensure_stack();
    CUfunction function = function_for(name);
    if (function == nullptr) {
        return 1;
    }
    const CUresult result = cuLaunchKernel(
        function,
        grid,
        1,
        1,
        block,
        1,
        1,
        0,
        static_cast<CUstream>(stream_ptr),
        args,
        nullptr);
    return result == CUDA_SUCCESS ? 0 : static_cast<int>(result);
}

unsigned grid_for(size_t n) {
    if (n == 0) {
        return 1;
    }
    size_t blocks = (n + 255) / 256;
    if (blocks > 2048) {
        blocks = 2048;
    }
    return static_cast<unsigned>(blocks);
}

} // namespace
} // namespace rgsafemath_rows

extern "C" {

int rgsafemath_cuda_repro_dot_rows_strided_f64(
    const double* d_x,
    const double* d_y,
    size_t rows,
    size_t width,
    size_t x_stride,
    size_t y_stride,
    double* d_out,
    void* stream_ptr) {
    if (rows == 0) {
        return 0;
    }
    const double* x = d_x;
    const double* y = d_y;
    uint64_t row_count = static_cast<uint64_t>(rows);
    uint64_t row_width = static_cast<uint64_t>(width);
    uint64_t stride_x = static_cast<uint64_t>(x_stride);
    uint64_t stride_y = static_cast<uint64_t>(y_stride);
    double* out = d_out;
    void* args[] = {&x, &y, &row_count, &row_width, &stride_x, &stride_y, &out};
    return rgsafemath_rows::launch("rgsafemath_repro_dot_rows_strided", args, rgsafemath_rows::grid_for(rows), 256, stream_ptr);
}

int rgsafemath_cuda_sum2_rows_acc_f64(
    const double* d_x, size_t rows, size_t width, double* d_out, void* stream_ptr) {
    if (rows == 0) {
        return 0;
    }
    const double* x = d_x;
    uint64_t row_count = static_cast<uint64_t>(rows);
    uint64_t row_width = static_cast<uint64_t>(width);
    double* out = d_out;
    void* args[] = {&x, &row_count, &row_width, &out};
    return rgsafemath_rows::launch("rgsafemath_sum2_rows_acc", args, rgsafemath_rows::grid_for(rows), 256, stream_ptr);
}

int rgsafemath_cuda_dot2_rows_acc_f64(
    const double* d_x, const double* d_y, size_t rows, size_t width, double* d_out, void* stream_ptr) {
    if (rows == 0) {
        return 0;
    }
    const double* x = d_x;
    const double* y = d_y;
    uint64_t row_count = static_cast<uint64_t>(rows);
    uint64_t row_width = static_cast<uint64_t>(width);
    double* out = d_out;
    void* args[] = {&x, &y, &row_count, &row_width, &out};
    return rgsafemath_rows::launch("rgsafemath_dot2_rows_acc", args, rgsafemath_rows::grid_for(rows), 256, stream_ptr);
}

int rgsafemath_cuda_mean2_f64(
    const double* d_x, size_t n, const double* d_count, double* d_out, void* stream_ptr) {
    const double* x = d_x;
    uint64_t length = static_cast<uint64_t>(n);
    const double* count = d_count;
    double* out = d_out;
    void* args[] = {&x, &length, &count, &out};
    return rgsafemath_rows::launch("rgsafemath_mean2_seq", args, 1, 1, stream_ptr);
}

int rgsafemath_cuda_mean2_rows_f64(
    const double* d_x, size_t rows, size_t width, double* d_out, void* stream_ptr) {
    if (rows == 0) {
        return 0;
    }
    const double* x = d_x;
    uint64_t row_count = static_cast<uint64_t>(rows);
    uint64_t row_width = static_cast<uint64_t>(width);
    double* out = d_out;
    void* args[] = {&x, &row_count, &row_width, &out};
    return rgsafemath_rows::launch("rgsafemath_mean2_rows", args, rgsafemath_rows::grid_for(rows), 256, stream_ptr);
}

int rgsafemath_cuda_log_sum_exp_rows_f64(
    const double* d_x, size_t rows, size_t width, double* d_out, void* stream_ptr) {
    if (rows == 0) {
        return 0;
    }
    const double* x = d_x;
    uint64_t row_count = static_cast<uint64_t>(rows);
    uint64_t row_width = static_cast<uint64_t>(width);
    double* out = d_out;
    void* args[] = {&x, &row_count, &row_width, &out};
    return rgsafemath_rows::launch("rgsafemath_log_sum_exp_rows", args, rgsafemath_rows::grid_for(rows), 256, stream_ptr);
}

int rgsafemath_cuda_log_softmax_rows_f64(
    const double* d_x, size_t rows, size_t width, double* d_out, void* stream_ptr) {
    if (rows == 0) {
        return 0;
    }
    const double* x = d_x;
    uint64_t row_count = static_cast<uint64_t>(rows);
    uint64_t row_width = static_cast<uint64_t>(width);
    double* out = d_out;
    void* args[] = {&x, &row_count, &row_width, &out};
    return rgsafemath_rows::launch("rgsafemath_log_softmax_rows", args, rgsafemath_rows::grid_for(rows), 256, stream_ptr);
}

} // extern "C"

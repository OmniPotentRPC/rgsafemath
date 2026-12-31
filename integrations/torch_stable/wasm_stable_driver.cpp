/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/*
 * Runs each CPU kernel registered through the stable ABI shim.
 * libtorch is not linked. CUDA registrations are not compiled.
 */
#include "kernel_cases.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
struct AtenTensorOpaque;
using AtenTensorHandle = AtenTensorOpaque *;

int32_t aoti_torch_dtype_float32(void);
int32_t aoti_torch_dtype_float64(void);
int32_t aoti_torch_dtype_bfloat16(void);
AtenTensorHandle rgs_shim_tensor(const void *data, const int64_t *sizes, int64_t rank, int32_t dtype);
AtenTensorHandle rgs_shim_zero_tensor(const int64_t *sizes, int64_t rank, int32_t dtype);
int rgs_shim_call(const char *name, AtenTensorHandle *args, int nargs, const int64_t *ints,
                  int nints, void *out, size_t out_cap, size_t *out_bytes, int32_t *out_dtype,
                  int64_t *out_numel);
int rgsafemath_stable_cuda_compiled(void);
}

/* The delete symbol is the shim's aoti_torch_delete_tensor_object. */
extern "C" int32_t aoti_torch_delete_tensor_object(AtenTensorHandle tensor);

namespace {

void print_hex(const char *name, const double *values, size_t n) {
    std::printf("%s", name);
    for (size_t i = 0; i < n; ++i) {
        uint64_t bits = 0;
        std::memcpy(&bits, &values[i], sizeof(bits));
        std::printf(" %016llx", static_cast<unsigned long long>(bits));
    }
    std::printf("\n");
}

int call_f64(const char *op, const char *key, AtenTensorHandle *args, int nargs, size_t expect,
             const std::vector<int64_t> &ints = {}) {
    double out[16] = {};
    size_t bytes = 0;
    int32_t dtype = 0;
    int64_t numel = 0;
    const int rc = rgs_shim_call(op, args, nargs, ints.data(), static_cast<int>(ints.size()), out,
                                 sizeof(out), &bytes, &dtype, &numel);
    if (rc != 0) {
        std::fprintf(stderr, "%s call failed %d\n", op, rc);
        return 1;
    }
    if (dtype != aoti_torch_dtype_float64() || static_cast<size_t>(numel) != expect) {
        std::fprintf(stderr, "%s dtype %d numel %lld\n", op, dtype, static_cast<long long>(numel));
        return 1;
    }
    print_hex(key, out, expect);
    std::printf("called %s\n", op);
    return 0;
}

AtenTensorHandle f64_tensor(const double *data, const int64_t *sizes, int64_t rank) {
    return rgs_shim_tensor(data, sizes, rank, aoti_torch_dtype_float64());
}

}  // namespace

int main() {
    std::puts("note stable ABI shim; libtorch did not run");
    if (rgsafemath_stable_cuda_compiled() != 0) {
        std::fprintf(stderr, "CUDA registrations were compiled\n");
        return 1;
    }
    std::puts("note cuda compiled 0");
    const int64_t n3[] = {3};
    const int64_t n2[] = {2};
    const int64_t n6[] = {6};
    const int64_t sq[] = {2, 2};
    int failed = 0;
    AtenTensorHandle a = f64_tensor(k_cancel, n3, 1);
    failed |= call_f64("sum2", "sum2", &a, 1, 1);
    failed |= call_f64("repro_sum", "repro_sum", &a, 1, 1);
    aoti_torch_delete_tensor_object(a);
    AtenTensorHandle overflow = f64_tensor(k_overflow, n2, 1);
    failed |= call_f64("sum2", "sum2_overflow", &overflow, 1, 1);
    aoti_torch_delete_tensor_object(overflow);
    AtenTensorHandle row = f64_tensor(k_row, n6, 1);
    AtenTensorHandle row_b = f64_tensor(k_row_b, n6, 1);
    AtenTensorHandle dots[] = {row, row_b};
    failed |= call_f64("dot2", "dot2", dots, 2, 1);
    failed |= call_f64("repro_dot", "repro_dot", dots, 2, 1);
    aoti_torch_delete_tensor_object(row);
    aoti_torch_delete_tensor_object(row_b);
    AtenTensorHandle ex = f64_tensor(k_erfcx, n3, 1);
    failed |= call_f64("erfcx", "erfcx", &ex, 1, 3);
    double y[3] = {};
    size_t bytes = 0;
    int32_t dtype = 0;
    int64_t numel = 0;
    if (rgs_shim_call("erfcx", &ex, 1, nullptr, 0, y, sizeof(y), &bytes, &dtype, &numel) != 0) {
        return 1;
    }
    AtenTensorHandle ey = f64_tensor(y, n3, 1);
    AtenTensorHandle deriv[] = {ex, ey};
    failed |= call_f64("erfcx_deriv", "erfcx_deriv", deriv, 2, 3);
    aoti_torch_delete_tensor_object(ex);
    aoti_torch_delete_tensor_object(ey);
    AtenTensorHandle lambert = f64_tensor(k_lambert, n2, 1);
    failed |= call_f64("lambert_w0", "lambert_w0", &lambert, 1, 2);
    aoti_torch_delete_tensor_object(lambert);
    AtenTensorHandle lse = f64_tensor(k_lse, n3, 1);
    failed |= call_f64("log_sum_exp", "log_sum_exp", &lse, 1, 1);
    aoti_torch_delete_tensor_object(lse);
    AtenTensorHandle mat_a = f64_tensor(k_A, sq, 2);
    AtenTensorHandle mat_b = f64_tensor(k_B, sq, 2);
    AtenTensorHandle mat_c = f64_tensor(k_C, sq, 2);
    AtenTensorHandle mats[] = {mat_a, mat_b};
    failed |= call_f64("ozaki2_matmul", "ozaki2", mats, 2, 4);
    AtenTensorHandle residual[] = {mat_a, mat_b, mat_c};
    failed |= call_f64("gemm_exact_residual", "gemm_residual", residual, 3, 4);
    aoti_torch_delete_tensor_object(mat_a);
    aoti_torch_delete_tensor_object(mat_b);
    aoti_torch_delete_tensor_object(mat_c);
    const int64_t rows[] = {2, 3};
    AtenTensorHandle grid = f64_tensor(k_row, rows, 2);
    AtenTensorHandle grid_b = f64_tensor(k_row_b, rows, 2);
    AtenTensorHandle grids[] = {grid, grid_b};
    failed |= call_f64("sum2_dim", "sum2_rows", &grid, 1, 2, {1, 0});
    failed |= call_f64("sum2_dim", "sum2_cols", &grid, 1, 3, {0, 1});
    failed |= call_f64("mean2_dim", "mean2_cols", &grid, 1, 3, {-2, 0});
    failed |= call_f64("dot2_dim", "dot2_rows", grids, 2, 2, {-1});
    aoti_torch_delete_tensor_object(grid_b);
    const double four = 4.0;
    AtenTensorHandle counted[] = {grid, f64_tensor(&four, nullptr, 0)};
    failed |= call_f64("mean2_by", "mean2_by", counted, 2, 1);
    aoti_torch_delete_tensor_object(counted[1]);
    aoti_torch_delete_tensor_object(grid);
    AtenTensorHandle logits = f64_tensor(k_lse_rows, rows, 2);
    failed |= call_f64("log_sum_exp_dim", "log_sum_exp_rows", &logits, 1, 2, {1, 1});
    failed |= call_f64("log_softmax_dim", "log_softmax_cols", &logits, 1, 6, {0});
    aoti_torch_delete_tensor_object(logits);
    AtenTensorHandle single = rgs_shim_tensor(k_f32, n3, 1, aoti_torch_dtype_float32());
    failed |= call_f64("as_float64", "as_float64", &single, 1, 3);
    aoti_torch_delete_tensor_object(single);
    AtenTensorHandle zeros = rgs_shim_zero_tensor(rows, 2, aoti_torch_dtype_float64());
    failed |= call_f64("sum2_dim", "sum2_zero_rows", &zeros, 1, 2, {1, 0});
    failed |= call_f64("as_float64", "as_float64_zero", &zeros, 1, 6);
    aoti_torch_delete_tensor_object(zeros);
    const int64_t bf_n[] = {2};
    AtenTensorHandle bf = rgs_shim_tensor(k_bf16_one_one, bf_n, 1, aoti_torch_dtype_bfloat16());
    failed |= call_f64("sum2", "sum2_bf16", &bf, 1, 1);
    aoti_torch_delete_tensor_object(bf);
    if (failed != 0) {
        std::fprintf(stderr, "torch stable shim failed\n");
        return 1;
    }
    std::puts("torch stable shim ok");
    return 0;
}

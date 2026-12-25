/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/*
 * Calls each CPU XLA FFI handler in rgsafemath_jax_ffi.cpp.
 * The call frame is the handler ABI from jaxlib 0.12.2.
 * This is not a JAX runtime. CUDA handlers are not built.
 */
#include "kernel_cases.h"
#include "xla/ffi/api/c_api.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
XLA_FFI_Error *rgsafemath_xla_repro_sum_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_sum2_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_repro_sum_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_sum2_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_repro_dot_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsm_repro_dot_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_dot2_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsm_dot2_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsm_repro_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsm_sum2_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_erfcx_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_erfcx_deriv_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_lambert_w0_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_log_sum_exp_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_log_sum_exp_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsm_log_sum_exp_rows_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_ozaki2_matmul_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsafemath_xla_ozaki2_matmul_batched_f64(XLA_FFI_CallFrame *);
XLA_FFI_Error *rgsm_ozaki2_matmul_batched_f64(XLA_FFI_CallFrame *);
}

namespace {

struct Err {
    XLA_FFI_Error_Code code;
    std::string message;
};

XLA_FFI_Error *err_create(XLA_FFI_Error_Create_Args *args) {
    auto *err = new Err;
    err->code = args->errc;
    err->message = args->message ? args->message : "";
    return reinterpret_cast<XLA_FFI_Error *>(err);
}

void err_details(XLA_FFI_Error_GetDetails_Args *args) {
    auto *err = reinterpret_cast<Err *>(args->error);
    args->message = err->message.c_str();
    args->errc = err->code;
}

void err_destroy(XLA_FFI_Error_Destroy_Args *args) {
    delete reinterpret_cast<Err *>(args->error);
}

XLA_FFI_Api g_api;

void init_api() {
    std::memset(&g_api, 0, sizeof(g_api));
    g_api.struct_size = XLA_FFI_Api_STRUCT_SIZE;
    g_api.api_version.struct_size = XLA_FFI_Api_Version_STRUCT_SIZE;
    g_api.api_version.major_version = XLA_FFI_API_MAJOR;
    g_api.api_version.minor_version = XLA_FFI_API_MINOR;
    g_api.XLA_FFI_Error_Create = err_create;
    g_api.XLA_FFI_Error_GetDetails = err_details;
    g_api.XLA_FFI_Error_Destroy = err_destroy;
}

struct Buf {
    XLA_FFI_Buffer buf;
    std::vector<int64_t> dims;
    std::vector<double> data;
};

void prepare(Buf &b, const double *src, size_t n, const int64_t *dims, int rank) {
    b.data.assign(n, 0.0);
    if (src != nullptr && n > 0) {
        std::memcpy(b.data.data(), src, n * sizeof(double));
    }
    b.dims.assign(dims, dims + rank);
    std::memset(&b.buf, 0, sizeof(b.buf));
    b.buf.struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
    b.buf.dtype = XLA_FFI_DataType_F64;
    b.buf.data = b.data.empty() ? nullptr : b.data.data();
    b.buf.rank = rank;
    b.buf.dims = rank ? b.dims.data() : nullptr;
}

using Handler = XLA_FFI_Error *(*)(XLA_FFI_CallFrame *);

int invoke(Handler fn, Buf *args, int nargs, Buf &out, const char *name) {
    XLA_FFI_ArgType types[3];
    void *ptrs[3];
    XLA_FFI_RetType rtype = XLA_FFI_RetType_BUFFER;
    void *rptr = &out.buf;
    for (int i = 0; i < nargs; ++i) {
        types[i] = XLA_FFI_ArgType_BUFFER;
        ptrs[i] = &args[i].buf;
    }
    XLA_FFI_CallFrame frame;
    std::memset(&frame, 0, sizeof(frame));
    frame.struct_size = XLA_FFI_CallFrame_STRUCT_SIZE;
    frame.api = &g_api;
    frame.stage = XLA_FFI_ExecutionStage_EXECUTE;
    frame.args.struct_size = XLA_FFI_Args_STRUCT_SIZE;
    frame.args.size = nargs;
    frame.args.types = types;
    frame.args.args = ptrs;
    frame.rets.struct_size = XLA_FFI_Rets_STRUCT_SIZE;
    frame.rets.size = 1;
    frame.rets.types = &rtype;
    frame.rets.rets = &rptr;
    frame.attrs.struct_size = XLA_FFI_Attrs_STRUCT_SIZE;
    XLA_FFI_Error *err = fn(&frame);
    if (err == nullptr) {
        return 0;
    }
    XLA_FFI_Error_GetDetails_Args details;
    std::memset(&details, 0, sizeof(details));
    details.struct_size = XLA_FFI_Error_GetDetails_Args_STRUCT_SIZE;
    details.error = err;
    g_api.XLA_FFI_Error_GetDetails(&details);
    std::fprintf(stderr, "%s failed code %d %s\n", name, static_cast<int>(details.errc),
                 details.message ? details.message : "");
    XLA_FFI_Error_Destroy_Args gone;
    std::memset(&gone, 0, sizeof(gone));
    gone.struct_size = XLA_FFI_Error_Destroy_Args_STRUCT_SIZE;
    gone.error = err;
    g_api.XLA_FFI_Error_Destroy(&gone);
    return 1;
}

void print_hex(const char *name, const std::vector<double> &values) {
    std::printf("%s", name);
    for (double value : values) {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        std::printf(" %016llx", static_cast<unsigned long long>(bits));
    }
    std::printf("\n");
}

int run_case(const char *key, std::initializer_list<Handler> handlers, const double *a, size_t an,
             const int64_t *ad, int ar, const double *b, size_t bn, const int64_t *bd, int br,
             size_t on, const int64_t *od, int orank) {
    std::vector<double> first;
    int index = 0;
    for (Handler handler : handlers) {
        Buf args[2];
        Buf out;
        int nargs = 1;
        prepare(args[0], a, an, ad, ar);
        if (b != nullptr) {
            prepare(args[1], b, bn, bd, br);
            nargs = 2;
        }
        prepare(out, nullptr, on, od, orank);
        const std::string symbol = std::string(key) + " #" + std::to_string(index);
        if (invoke(handler, args, nargs, out, symbol.c_str()) != 0) {
            return 1;
        }
        if (index == 0) {
            first = out.data;
            print_hex(key, out.data);
        } else if (out.data != first) {
            std::fprintf(stderr, "%s handler %d disagreed with the first handler\n", key, index);
            return 1;
        }
        std::printf("called %s\n", symbol.c_str());
        ++index;
    }
    return 0;
}

}  // namespace

int main() {
    init_api();
    std::puts("note XLA FFI handler ABI, not a JAX runtime");
    const int64_t rank1[] = {3};
    const int64_t rank1_2[] = {2};
    const int64_t rank1_6[] = {6};
    const int64_t rank2[] = {2, 3};
    const int64_t rank2_sq[] = {2, 2};
    const int64_t rank3[] = {1, 2, 2};
    const int64_t scalar_rank = 0;
    int failed = 0;
    failed |= run_case("sum2", {rgsafemath_xla_sum2_f64}, k_cancel, 3, rank1, 1, nullptr, 0,
                       nullptr, 0, 1, nullptr, scalar_rank);
    failed |= run_case("sum2_overflow", {rgsafemath_xla_sum2_f64}, k_overflow, 2, rank1_2, 1,
                       nullptr, 0, nullptr, 0, 1, nullptr, scalar_rank);
    failed |= run_case("repro_sum", {rgsafemath_xla_repro_sum_f64}, k_cancel, 3, rank1, 1, nullptr,
                       0, nullptr, 0, 1, nullptr, scalar_rank);
    failed |= run_case("sum2_rows", {rgsafemath_xla_sum2_rows_f64, rgsm_sum2_rows_f64}, k_row, 6,
                       rank2, 2, nullptr, 0, nullptr, 0, 2, rank1_2, 1);
    failed |= run_case("repro_sum_rows", {rgsafemath_xla_repro_sum_rows_f64, rgsm_repro_rows_f64},
                       k_row, 6, rank2, 2, nullptr, 0, nullptr, 0, 2, rank1_2, 1);
    failed |= run_case("dot2_rows", {rgsafemath_xla_dot2_rows_f64, rgsm_dot2_rows_f64}, k_row, 6,
                       rank2, 2, k_row_b, 6, rank2, 2, 2, rank1_2, 1);
    failed |= run_case("repro_dot_rows",
                       {rgsafemath_xla_repro_dot_rows_f64, rgsm_repro_dot_rows_f64}, k_row, 6, rank2,
                       2, k_row_b, 6, rank2, 2, 2, rank1_2, 1);
    failed |= run_case("erfcx", {rgsafemath_xla_erfcx_f64}, k_erfcx, 3, rank1, 1, nullptr, 0,
                       nullptr, 0, 3, rank1, 1);
    failed |= run_case("dot2", {rgsafemath_xla_dot2_rows_f64}, k_row, 6, rank1_6, 1, k_row_b, 6,
                       rank1_6, 1, 1, nullptr, scalar_rank);
    failed |= run_case("repro_dot", {rgsafemath_xla_repro_dot_rows_f64}, k_row, 6, rank1_6, 1,
                       k_row_b, 6, rank1_6, 1, 1, nullptr, scalar_rank);
    double y_erfcx[3] = {};
    {
        Buf in;
        Buf out;
        prepare(in, k_erfcx, 3, rank1, 1);
        prepare(out, nullptr, 3, rank1, 1);
        if (invoke(rgsafemath_xla_erfcx_f64, &in, 1, out, "erfcx seed") != 0) {
            return 1;
        }
        std::memcpy(y_erfcx, out.data.data(), sizeof(y_erfcx));
    }
    failed |= run_case("erfcx_deriv", {rgsafemath_xla_erfcx_deriv_f64}, k_erfcx, 3, rank1, 1,
                       y_erfcx, 3, rank1, 1, 3, rank1, 1);
    failed |= run_case("lambert_w0", {rgsafemath_xla_lambert_w0_f64}, k_lambert, 2, rank1_2, 1,
                       nullptr, 0, nullptr, 0, 2, rank1_2, 1);
    failed |= run_case("log_sum_exp", {rgsafemath_xla_log_sum_exp_f64}, k_lse, 3, rank1, 1, nullptr,
                       0, nullptr, 0, 1, nullptr, scalar_rank);
    failed |= run_case("log_sum_exp_rows",
                       {rgsafemath_xla_log_sum_exp_rows_f64, rgsm_log_sum_exp_rows_f64}, k_lse_rows,
                       6, rank2, 2, nullptr, 0, nullptr, 0, 2, rank1_2, 1);
    failed |= run_case("ozaki2", {rgsafemath_xla_ozaki2_matmul_f64}, k_A, 4, rank2_sq, 2, k_B, 4,
                       rank2_sq, 2, 4, rank2_sq, 2);
    failed |= run_case("ozaki2_batch",
                       {rgsafemath_xla_ozaki2_matmul_batched_f64, rgsm_ozaki2_matmul_batched_f64},
                       k_A, 4, rank3, 3, k_B, 4, rank3, 3, 4, rank3, 3);
    if (failed != 0) {
        std::fprintf(stderr, "jax ffi handler abi failed\n");
        return 1;
    }
    std::puts("jax ffi handler abi ok");
    return 0;
}

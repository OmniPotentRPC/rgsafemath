/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/*
 * LibTorch stable-ABI kernels for rgsafemath::*.
 *
 * Checked against the PyTorch 2.16.0 headers (torch/csrc/stable/library.h,
 * ops.h, tensor_struct.h, macros.h, torch/headeronly/core/enum_tag.h,
 * torch/csrc/inductor/aoti_torch/c/shim.h):
 *   STABLE_TORCH_LIBRARY / STABLE_TORCH_LIBRARY_IMPL / TORCH_BOX
 *   StableLibrary::def(schema, std::vector<at::Tag>) -> torch_library_def_with_tags
 *   StableLibrary::impl -> torch_library_impl_v2 when TORCH_FEATURE_VERSION >= 2.16
 *   torch::stable::{empty_like,contiguous,new_empty}
 *   Tensor::{numel,dim,size,scalar_type,is_cpu,is_cuda,is_conj,is_neg,
 *            get_device_index,const_data_ptr,mutable_data_ptr}
 *   STD_TORCH_CHECK, STABLE_TORCH_ERROR_CODE_CHECK
 *   aoti_torch_get_current_cuda_stream (libtorch_cuda.so, not libtorch_cpu.so)
 *
 * CPU numerics call include/rgsafemath.h. erfcx_deriv follows
 * python/rgsafemath/torch_ops.py, not include/rgsafemath_enzyme.h.
 * Compile this file with -ffp-contract=off.
 */

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/version.h>
#include <torch/headeronly/core/ScalarType.h>

#include <rgsafemath.h>

#ifdef RGSAFEMATH_STABLE_WITH_CUDA
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
// shim.h declares aoti_torch_get_current_cuda_stream only under USE_CUDA,
// a libtorch build macro. The installed 2.16 header has this prototype at
// torch/csrc/inductor/aoti_torch/c/shim.h, and libtorch_cuda.so exports it.
extern "C" AOTITorchError aoti_torch_get_current_cuda_stream(
    int32_t device_index,
    void** ret_stream);
#endif

#include <cstddef>
#include <cstdint>
#include <vector>

static_assert(
    TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0,
    "rgsafemath stable kernels require PyTorch 2.16 headers");

namespace rgsm_stable {
namespace {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

size_t as_size(int64_t n, const char* what) {
  STD_TORCH_CHECK(n >= 0, what, " is negative");
  return static_cast<size_t>(n);
}

size_t count_of(const Tensor& t) {
  return as_size(t.numel(), "numel");
}

void check_status(int32_t rc, const char* op) {
  STD_TORCH_CHECK(rc == RGSAFEMATH_OK, "rgsafemath::", op, " failed with status ", rc);
}

void check_aligned(const void* ptr, int64_t n, size_t align, const char* what) {
  if (n == 0) {
    return;
  }
  STD_TORCH_CHECK(ptr != nullptr, what, " has a null data pointer");
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  STD_TORCH_CHECK(addr % align == 0, what, " is not aligned to ", align, " bytes");
}

Tensor prepared(const Tensor& t, const char* op) {
  Tensor out = torch::stable::contiguous(t);
  STD_TORCH_CHECK(
      !out.is_conj() && !out.is_neg(),
      "rgsafemath::",
      op,
      " does not accept conjugated or negated tensors");
  return out;
}

bool same_shape(const Tensor& a, const Tensor& b) {
  if (a.dim() != b.dim()) {
    return false;
  }
  for (int64_t i = 0; i < a.dim(); ++i) {
    if (a.size(i) != b.size(i)) {
      return false;
    }
  }
  return true;
}

void require_shape(const Tensor& a, const Tensor& b, const char* op) {
  STD_TORCH_CHECK(same_shape(a, b), "rgsafemath::", op, " requires identical shapes");
}

void require_f64(const Tensor& t, const char* op) {
  STD_TORCH_CHECK(
      t.scalar_type() == ScalarType::Double,
      "rgsafemath::",
      op,
      " requires float64");
}

const double* f64_in(const Tensor& t, const char* op) {
  require_f64(t, op);
  const void* raw = t.const_data_ptr();
  check_aligned(raw, t.numel(), alignof(double), op);
  return static_cast<const double*>(raw);
}

double* f64_out(Tensor& t, const char* op) {
  require_f64(t, op);
  void* raw = t.mutable_data_ptr();
  check_aligned(raw, t.numel(), alignof(double), op);
  return static_cast<double*>(raw);
}

Tensor cpu_scalar(const Tensor& like, double value) {
  Tensor out = torch::stable::new_empty(
      like, std::vector<int64_t>{}, ScalarType::Double);
  STD_TORCH_CHECK(out.is_cpu(), "rgsafemath scalar output is not a CPU tensor");
  *static_cast<double*>(out.mutable_data_ptr()) = value;
  return out;
}

Tensor matrix_out(const Tensor& like, int64_t rows, int64_t cols) {
  return torch::stable::new_empty(
      like, std::vector<int64_t>{rows, cols}, ScalarType::Double);
}

void require_matmul(
    const Tensor& a,
    const Tensor& b,
    const Tensor* c,
    const char* op) {
  STD_TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "rgsafemath::", op, " expects 2D inputs");
  STD_TORCH_CHECK(
      a.size(1) == b.size(0), "rgsafemath::", op, " contract dimension mismatch");
  if (c != nullptr) {
    STD_TORCH_CHECK(c->dim() == 2, "rgsafemath::", op, " expects 2D inputs");
    STD_TORCH_CHECK(
        c->size(0) == a.size(0) && c->size(1) == b.size(1),
        "rgsafemath::",
        op,
        " residual shape mismatch");
  }
}

const uint16_t* bf16_bits(const Tensor& t, const char* op) {
  STD_TORCH_CHECK(
      t.scalar_type() == ScalarType::BFloat16,
      "rgsafemath::",
      op,
      " expected bfloat16");
  const void* raw = t.const_data_ptr();
  check_aligned(raw, t.numel(), alignof(uint16_t), op);
  return static_cast<const uint16_t*>(raw);
}

// Python: -(1/sqrt(pi) * t) * poly, with poly = c_k - t * poly and no FMA.
double mul_exact(double a, double b) {
  volatile double product = a * b;
  return product;
}

double sub_mul(double ck, double t, double poly) {
  return ck - mul_exact(t, poly);
}

double erfcx_deriv_at(double x, double y) {
  // c_k = (2*k+1)!! / 2**k for k = 0..13. Hex literals match the Python
  // float64 constants in torch_ops.py.
  constexpr double kInvSqrtPi = 0x1.20dd750429b6dp-1;
  constexpr double kTwoOverSqrtPi = 0x1.20dd750429b6dp+0;
  constexpr double kSeries[14] = {
      0x1.0000000000000p+0,  0x1.8000000000000p+0,  0x1.e000000000000p+1,
      0x1.a400000000000p+3,  0x1.d880000000000p+5,  0x1.44d8000000000p+8,
      0x1.07ef800000000p+11, 0x1.eee1100000000p+13, 0x1.06e7908000000p+17,
      0x1.3832fb9800000p+20, 0x1.99c2ea3780000p+23, 0x1.26841857e4000p+27,
      0x1.cc2e660954400p+30, 0x1.84472617df160p+34,
  };
  // NaN compares false, matching `x >= 10` in the Python mask.
  if (x >= 10.0) {
    const double t = 1.0 / mul_exact(x, x);
    double poly = kSeries[13];
    for (int i = 12; i >= 0; --i) {
      poly = sub_mul(kSeries[i], t, poly);
    }
    const double neg_inv_t = -mul_exact(kInvSqrtPi, t);
    return mul_exact(neg_inv_t, poly);
  }
  return rgsafemath_exact_fma(mul_exact(2.0, x), y, -kTwoOverSqrtPi);
}

Tensor sum2_cpu(const Tensor& x) {
  Tensor xc = prepared(x, "sum2");
  STD_TORCH_CHECK(xc.is_cpu(), "rgsafemath::sum2 CPU kernel expected a CPU tensor");
  const auto dt = xc.scalar_type();
  double value = 0.0;
  if (dt == ScalarType::BFloat16) {
    value = rgsafemath_sum_bf16(bf16_bits(xc, "rgsafemath::sum2"), count_of(xc));
  } else {
    value = rgsafemath_sum2(f64_in(xc, "rgsafemath::sum2"), count_of(xc));
  }
  return cpu_scalar(xc, value);
}

Tensor repro_sum_cpu(const Tensor& x) {
  Tensor xc = prepared(x, "repro_sum");
  STD_TORCH_CHECK(xc.is_cpu(), "rgsafemath::repro_sum CPU kernel expected a CPU tensor");
  const auto dt = xc.scalar_type();
  double value = 0.0;
  if (dt == ScalarType::BFloat16) {
    value = rgsafemath_repro_sum_bf16(bf16_bits(xc, "rgsafemath::repro_sum"), count_of(xc));
  } else {
    value = rgsafemath_repro_sum(f64_in(xc, "rgsafemath::repro_sum"), count_of(xc));
  }
  return cpu_scalar(xc, value);
}

Tensor dot2_cpu(const Tensor& x, const Tensor& y) {
  Tensor xc = prepared(x, "dot2");
  Tensor yc = prepared(y, "dot2");
  STD_TORCH_CHECK(xc.is_cpu() && yc.is_cpu(), "rgsafemath::dot2 CPU kernel expected CPU tensors");
  require_shape(xc, yc, "dot2");
  const double value = rgsafemath_dot2(
      f64_in(xc, "rgsafemath::dot2"), f64_in(yc, "rgsafemath::dot2"), count_of(xc));
  return cpu_scalar(xc, value);
}

Tensor repro_dot_cpu(const Tensor& x, const Tensor& y) {
  Tensor xc = prepared(x, "repro_dot");
  Tensor yc = prepared(y, "repro_dot");
  STD_TORCH_CHECK(
      xc.is_cpu() && yc.is_cpu(), "rgsafemath::repro_dot CPU kernel expected CPU tensors");
  require_shape(xc, yc, "repro_dot");
  const double value = rgsafemath_repro_dot(
      f64_in(xc, "rgsafemath::repro_dot"),
      f64_in(yc, "rgsafemath::repro_dot"),
      count_of(xc));
  return cpu_scalar(xc, value);
}

Tensor erfcx_cpu(const Tensor& x) {
  Tensor xc = prepared(x, "erfcx");
  STD_TORCH_CHECK(xc.is_cpu(), "rgsafemath::erfcx CPU kernel expected a CPU tensor");
  Tensor out = torch::stable::empty_like(xc);
  check_status(
      rgsafemath_erfcx_slice(f64_in(xc, "rgsafemath::erfcx"), f64_out(out, "rgsafemath::erfcx"), count_of(xc)),
      "erfcx");
  return out;
}

Tensor erfcx_deriv_cpu(const Tensor& x, const Tensor& y) {
  Tensor xc = prepared(x, "erfcx_deriv");
  Tensor yc = prepared(y, "erfcx_deriv");
  STD_TORCH_CHECK(
      xc.is_cpu() && yc.is_cpu(), "rgsafemath::erfcx_deriv CPU kernel expected CPU tensors");
  require_shape(xc, yc, "erfcx_deriv");
  const double* xs = f64_in(xc, "rgsafemath::erfcx_deriv");
  const double* ys = f64_in(yc, "rgsafemath::erfcx_deriv");
  Tensor out = torch::stable::empty_like(xc);
  double* dst = f64_out(out, "rgsafemath::erfcx_deriv");
  const int64_t n = xc.numel();
  for (int64_t i = 0; i < n; ++i) {
    dst[i] = erfcx_deriv_at(xs[i], ys[i]);
  }
  return out;
}

Tensor lambert_w0_cpu(const Tensor& z) {
  Tensor zc = prepared(z, "lambert_w0");
  STD_TORCH_CHECK(zc.is_cpu(), "rgsafemath::lambert_w0 CPU kernel expected a CPU tensor");
  const double* src = f64_in(zc, "rgsafemath::lambert_w0");
  Tensor out = torch::stable::empty_like(zc);
  double* dst = f64_out(out, "rgsafemath::lambert_w0");
  const int64_t n = zc.numel();
  for (int64_t i = 0; i < n; ++i) {
    dst[i] = rgsafemath_lambert_w0_certified(src[i]);
  }
  return out;
}

Tensor log_sum_exp_cpu(const Tensor& x) {
  Tensor xc = prepared(x, "log_sum_exp");
  STD_TORCH_CHECK(xc.is_cpu(), "rgsafemath::log_sum_exp CPU kernel expected a CPU tensor");
  const double value =
      rgsafemath_log_sum_exp_certified(f64_in(xc, "rgsafemath::log_sum_exp"), count_of(xc));
  return cpu_scalar(xc, value);
}

Tensor ozaki2_matmul_cpu(const Tensor& a, const Tensor& b) {
  Tensor ac = prepared(a, "ozaki2_matmul");
  Tensor bc = prepared(b, "ozaki2_matmul");
  STD_TORCH_CHECK(
      ac.is_cpu() && bc.is_cpu(), "rgsafemath::ozaki2_matmul CPU kernel expected CPU tensors");
  require_matmul(ac, bc, nullptr, "ozaki2_matmul");
  const int64_t rows = ac.size(0);
  const int64_t k = ac.size(1);
  const int64_t cols = bc.size(1);
  Tensor out = matrix_out(ac, rows, cols);
  // nullptr bound selects OzakiMode::Accurate, the same mode as certified=False.
  check_status(
      rgsafemath_ozaki2_gemm(
          f64_in(ac, "rgsafemath::ozaki2_matmul"),
          f64_in(bc, "rgsafemath::ozaki2_matmul"),
          as_size(rows, "ozaki2 rows"),
          as_size(k, "ozaki2 k"),
          as_size(cols, "ozaki2 cols"),
          f64_out(out, "rgsafemath::ozaki2_matmul"),
          nullptr),
      "ozaki2_matmul");
  return out;
}

Tensor gemm_exact_residual_cpu(const Tensor& a, const Tensor& b, const Tensor& c) {
  Tensor ac = prepared(a, "gemm_exact_residual");
  Tensor bc = prepared(b, "gemm_exact_residual");
  Tensor cc = prepared(c, "gemm_exact_residual");
  STD_TORCH_CHECK(
      ac.is_cpu() && bc.is_cpu() && cc.is_cpu(),
      "rgsafemath::gemm_exact_residual CPU kernel expected CPU tensors");
  require_matmul(ac, bc, &cc, "gemm_exact_residual");
  const int64_t rows = ac.size(0);
  const int64_t k = ac.size(1);
  const int64_t cols = bc.size(1);
  Tensor out = matrix_out(ac, rows, cols);
  check_status(
      rgsafemath_gemm_exact_residual(
          f64_in(ac, "rgsafemath::gemm_exact_residual"),
          f64_in(bc, "rgsafemath::gemm_exact_residual"),
          f64_in(cc, "rgsafemath::gemm_exact_residual"),
          as_size(rows, "gemm rows"),
          as_size(k, "gemm k"),
          as_size(cols, "gemm cols"),
          f64_out(out, "rgsafemath::gemm_exact_residual")),
      "gemm_exact_residual");
  return out;
}

#ifdef RGSAFEMATH_STABLE_WITH_CUDA

extern "C" {
int rgsafemath_cuda_sum2_f64(const double* x, size_t n, double* out, void* stream);
int rgsafemath_cuda_repro_sum_f64(const double* x, size_t n, double* out, void* stream);
int rgsafemath_cuda_dot2_f64(
    const double* x, const double* y, size_t n, double* out, void* stream);
int rgsafemath_cuda_repro_dot_f64(
    const double* x, const double* y, size_t n, double* out, void* stream);
int rgsafemath_cuda_erfcx_f64(const double* x, double* out, size_t n, void* stream);
int rgsafemath_cuda_erfcx_deriv_f64(
    const double* x, const double* y, double* out, size_t n, void* stream);
}

void* current_cuda_stream(const Tensor& t) {
  void* stream = nullptr;
  const int32_t index = static_cast<int32_t>(t.get_device_index());
  STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(index, &stream));
  return stream;
}

void check_cuda(int rc, const char* op) {
  STD_TORCH_CHECK(rc == 0, "rgsafemath CUDA kernel ", op, " failed with cudaError ", rc);
}

Tensor cuda_scalar(const Tensor& like) {
  Tensor out = torch::stable::new_empty(like, std::vector<int64_t>{}, ScalarType::Double);
  STD_TORCH_CHECK(out.is_cuda(), "rgsafemath CUDA scalar output is not a CUDA tensor");
  return out;
}

Tensor sum2_cuda(const Tensor& x) {
  Tensor xc = prepared(x, "sum2");
  STD_TORCH_CHECK(xc.is_cuda(), "rgsafemath::sum2 CUDA kernel expected a CUDA tensor");
  Tensor out = cuda_scalar(xc);
  check_cuda(
      rgsafemath_cuda_sum2_f64(
          f64_in(xc, "rgsafemath::sum2"),
          count_of(xc),
          f64_out(out, "rgsafemath::sum2"),
          current_cuda_stream(xc)),
      "sum2");
  return out;
}

Tensor repro_sum_cuda(const Tensor& x) {
  Tensor xc = prepared(x, "repro_sum");
  STD_TORCH_CHECK(xc.is_cuda(), "rgsafemath::repro_sum CUDA kernel expected a CUDA tensor");
  Tensor out = cuda_scalar(xc);
  check_cuda(
      rgsafemath_cuda_repro_sum_f64(
          f64_in(xc, "rgsafemath::repro_sum"),
          count_of(xc),
          f64_out(out, "rgsafemath::repro_sum"),
          current_cuda_stream(xc)),
      "repro_sum");
  return out;
}

Tensor dot2_cuda(const Tensor& x, const Tensor& y) {
  Tensor xc = prepared(x, "dot2");
  Tensor yc = prepared(y, "dot2");
  STD_TORCH_CHECK(
      xc.is_cuda() && yc.is_cuda(), "rgsafemath::dot2 CUDA kernel expected CUDA tensors");
  require_shape(xc, yc, "dot2");
  Tensor out = cuda_scalar(xc);
  check_cuda(
      rgsafemath_cuda_dot2_f64(
          f64_in(xc, "rgsafemath::dot2"),
          f64_in(yc, "rgsafemath::dot2"),
          count_of(xc),
          f64_out(out, "rgsafemath::dot2"),
          current_cuda_stream(xc)),
      "dot2");
  return out;
}

Tensor repro_dot_cuda(const Tensor& x, const Tensor& y) {
  Tensor xc = prepared(x, "repro_dot");
  Tensor yc = prepared(y, "repro_dot");
  STD_TORCH_CHECK(
      xc.is_cuda() && yc.is_cuda(), "rgsafemath::repro_dot CUDA kernel expected CUDA tensors");
  require_shape(xc, yc, "repro_dot");
  Tensor out = cuda_scalar(xc);
  check_cuda(
      rgsafemath_cuda_repro_dot_f64(
          f64_in(xc, "rgsafemath::repro_dot"),
          f64_in(yc, "rgsafemath::repro_dot"),
          count_of(xc),
          f64_out(out, "rgsafemath::repro_dot"),
          current_cuda_stream(xc)),
      "repro_dot");
  return out;
}

Tensor erfcx_cuda(const Tensor& x) {
  Tensor xc = prepared(x, "erfcx");
  STD_TORCH_CHECK(xc.is_cuda(), "rgsafemath::erfcx CUDA kernel expected a CUDA tensor");
  Tensor out = torch::stable::empty_like(xc);
  check_cuda(
      rgsafemath_cuda_erfcx_f64(
          f64_in(xc, "rgsafemath::erfcx"),
          f64_out(out, "rgsafemath::erfcx"),
          count_of(xc),
          current_cuda_stream(xc)),
      "erfcx");
  return out;
}

Tensor erfcx_deriv_cuda(const Tensor& x, const Tensor& y) {
  Tensor xc = prepared(x, "erfcx_deriv");
  Tensor yc = prepared(y, "erfcx_deriv");
  STD_TORCH_CHECK(
      xc.is_cuda() && yc.is_cuda(),
      "rgsafemath::erfcx_deriv CUDA kernel expected CUDA tensors");
  require_shape(xc, yc, "erfcx_deriv");
  Tensor out = torch::stable::empty_like(xc);
  check_cuda(
      rgsafemath_cuda_erfcx_deriv_f64(
          f64_in(xc, "rgsafemath::erfcx_deriv"),
          f64_in(yc, "rgsafemath::erfcx_deriv"),
          f64_out(out, "rgsafemath::erfcx_deriv"),
          count_of(xc),
          current_cuda_stream(xc)),
      "erfcx_deriv");
  return out;
}

#endif  // RGSAFEMATH_STABLE_WITH_CUDA

}  // namespace
}  // namespace rgsm_stable

STABLE_TORCH_LIBRARY(rgsafemath, m) {
  const std::vector<torch::headeronly::Tag> tags{
      torch::headeronly::Tag::pt2_compliant_tag};
  const char* schemas[] = {
      "sum2(Tensor x) -> Tensor",
      "repro_sum(Tensor x) -> Tensor",
      "dot2(Tensor x, Tensor y) -> Tensor",
      "repro_dot(Tensor x, Tensor y) -> Tensor",
      "erfcx(Tensor x) -> Tensor",
      "erfcx_deriv(Tensor x, Tensor y) -> Tensor",
      "lambert_w0(Tensor z) -> Tensor",
      "log_sum_exp(Tensor x) -> Tensor",
      "ozaki2_matmul(Tensor a, Tensor b) -> Tensor",
      "gemm_exact_residual(Tensor a, Tensor b, Tensor c) -> Tensor",
  };
  for (const char* schema : schemas) {
    m.def(schema, tags);
  }
}

STABLE_TORCH_LIBRARY_IMPL(rgsafemath, CPU, m) {
  m.impl("sum2", TORCH_BOX(&rgsm_stable::sum2_cpu));
  m.impl("repro_sum", TORCH_BOX(&rgsm_stable::repro_sum_cpu));
  m.impl("dot2", TORCH_BOX(&rgsm_stable::dot2_cpu));
  m.impl("repro_dot", TORCH_BOX(&rgsm_stable::repro_dot_cpu));
  m.impl("erfcx", TORCH_BOX(&rgsm_stable::erfcx_cpu));
  m.impl("erfcx_deriv", TORCH_BOX(&rgsm_stable::erfcx_deriv_cpu));
  m.impl("lambert_w0", TORCH_BOX(&rgsm_stable::lambert_w0_cpu));
  m.impl("log_sum_exp", TORCH_BOX(&rgsm_stable::log_sum_exp_cpu));
  m.impl("ozaki2_matmul", TORCH_BOX(&rgsm_stable::ozaki2_matmul_cpu));
  m.impl("gemm_exact_residual", TORCH_BOX(&rgsm_stable::gemm_exact_residual_cpu));
}

#ifdef RGSAFEMATH_STABLE_WITH_CUDA
STABLE_TORCH_LIBRARY_IMPL(rgsafemath, CUDA, m) {
  m.impl("sum2", TORCH_BOX(&rgsm_stable::sum2_cuda));
  m.impl("repro_sum", TORCH_BOX(&rgsm_stable::repro_sum_cuda));
  m.impl("dot2", TORCH_BOX(&rgsm_stable::dot2_cuda));
  m.impl("repro_dot", TORCH_BOX(&rgsm_stable::repro_dot_cuda));
  m.impl("erfcx", TORCH_BOX(&rgsm_stable::erfcx_cuda));
  m.impl("erfcx_deriv", TORCH_BOX(&rgsm_stable::erfcx_deriv_cuda));
}
#endif

extern "C" int rgsafemath_stable_cuda_compiled(void) {
#ifdef RGSAFEMATH_STABLE_WITH_CUDA
  return 1;
#else
  return 0;
#endif
}

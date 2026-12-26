// Peers for Eigen, as a user of dynamic matrices writes the operations.
//
//   c++ -O3 -march=native -DNDEBUG -std=c++20 -fPIC -shared -DPEER_NAME='"eigen-3.4.1"' \
//       -I"$EIGEN_INCLUDE" arm_eigen.cpp -o arm_eigen-3.4.1.so
//
// Three rows come out of one build: `norm`, `stableNorm` and `blueNorm` differ in the nrm2
// column only, and the two guarded norms offer no other kernel.

#include <cstddef>
#include <cstdio>

#include <Eigen/Dense>

#include "peer.h"

#ifndef PEER_NAME
#error "define PEER_NAME"
#endif

namespace {

using Eigen::Index;
using Eigen::Map;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Vec = Map<const VectorXd>;
using Mat = Map<const MatrixXd>;

Index len(std::size_t n) { return static_cast<Index>(n); }

double dot(const double *x, const double *y, std::size_t n) {
  return Vec(x, len(n)).dot(Vec(y, len(n)));
}

double nrm2(const double *x, std::size_t n) { return Vec(x, len(n)).norm(); }

double nrm2_stable(const double *x, std::size_t n) { return Vec(x, len(n)).stableNorm(); }

double nrm2_blue(const double *x, std::size_t n) { return Vec(x, len(n)).blueNorm(); }

double sum(const double *x, std::size_t n) { return Vec(x, len(n)).sum(); }

double asum(const double *x, std::size_t n) { return Vec(x, len(n)).cwiseAbs().sum(); }

void axpy(double alpha, const double *x, double *y, std::size_t n) {
  Map<VectorXd> out(y, len(n));
  out.noalias() += alpha * Vec(x, len(n));
}

void gemv(const double *a, std::size_t m, std::size_t n, const double *x, double *y) {
  Map<VectorXd> out(y, len(m));
  out.noalias() = Mat(a, len(m), len(n)) * Vec(x, len(n));
}

void gemm(const double *a, const double *b, std::size_t m, std::size_t k, std::size_t n,
          double *c) {
  Map<MatrixXd> out(c, len(m), len(n));
  out.noalias() = Mat(a, len(m), len(k)) * Mat(b, len(k), len(n));
}

void syrk(const double *a, std::size_t n, std::size_t k, double *c) {
  Map<MatrixXd> out(c, len(n), len(n));
  out.triangularView<Eigen::Lower>().setZero();
  out.selfadjointView<Eigen::Lower>().rankUpdate(Mat(a, len(n), len(k)));
}

int potrf(double *a, std::size_t n) {
  Map<MatrixXd> in_place(a, len(n), len(n));
  Eigen::LLT<Eigen::Ref<MatrixXd>, Eigen::Lower> factor(in_place);
  return factor.info() == Eigen::Success ? 0 : 1;
}

char detail[160];

peer rows[3] = {
    {PEER_NAME, detail, dot, nrm2, sum, asum, axpy, gemv, gemm, syrk, potrf},
    {PEER_NAME "-stable", detail, nullptr, nrm2_stable, nullptr, nullptr, nullptr, nullptr,
     nullptr, nullptr, nullptr},
    {PEER_NAME "-blue", detail, nullptr, nrm2_blue, nullptr, nullptr, nullptr, nullptr, nullptr,
     nullptr, nullptr},
};

} // namespace

extern "C" const peer *peer_get(int index) {
  if (index < 0 || index >= 3) return nullptr;
#if defined(EIGEN_PATCH_VERSION)
  std::snprintf(detail, sizeof detail, "Eigen %d.%d.%d %s threads=%d", EIGEN_MAJOR_VERSION,
                EIGEN_MINOR_VERSION, EIGEN_PATCH_VERSION, Eigen::SimdInstructionSetsInUse(),
                Eigen::nbThreads());
#else
  std::snprintf(detail, sizeof detail, "Eigen %d.%d.%d %s threads=%d", EIGEN_WORLD_VERSION,
                EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION, Eigen::SimdInstructionSetsInUse(),
                Eigen::nbThreads());
#endif
  return &rows[index];
}

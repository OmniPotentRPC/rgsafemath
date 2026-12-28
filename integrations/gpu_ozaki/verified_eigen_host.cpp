// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include "verified_spectrum.hpp"

#include <Eigen/Eigenvalues>

int main() {
    Eigen::setNbThreads(1);
    return verified_spectrum::run([](int n, double* matrix, double* values) {
        Eigen::Map<Eigen::MatrixXd> a(matrix, n, n);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solve(a);
        if (solve.info() != Eigen::Success) throw std::runtime_error("eigen decomposition");
        Eigen::Map<Eigen::VectorXd>(values, n) = solve.eigenvalues();
        a = solve.eigenvectors();
    });
}

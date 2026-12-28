// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include "verified_system.hpp"

#include <Eigen/Cholesky>
#include <utility>

int main() {
    Eigen::setNbThreads(1);
    using Matrix = Eigen::MatrixXd;
    return verified_system::run([](int n, int columns, const std::vector<double>& a) {
        Eigen::LLT<Matrix> factor(Eigen::Map<const Matrix>(a.data(), n, n));
        if (factor.info() != Eigen::Success) throw std::runtime_error("Cholesky factor");
        return [n, columns, factor = std::move(factor)](std::span<double> x) {
            Eigen::Map<Matrix> rhs(x.data(), n, columns);
            rhs = factor.solve(rhs).eval();
            return true;
        };
    });
}

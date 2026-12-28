// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

// A device factor is a preconditioner for the proof. Keep it resident
// across calls to POTRS. Only the original A, B and the retained terms
// of the candidate solution enter the rounding check.
#include "verified_device.hpp"
#include "verified_system.hpp"

namespace {
using verified_device::check;
using verified_device::Device;
using verified_device::Handle;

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

}  // namespace

int main() {
    try {
        Handle handle;
        return verified_system::run([&](int n, int columns, const std::vector<double>& a) {
            return Factor(handle, n, columns, a);
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

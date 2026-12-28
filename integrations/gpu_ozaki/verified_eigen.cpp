// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#include "verified_device.hpp"
#include "verified_spectrum.hpp"

int main() {
    using namespace verified_device;
    try {
        Handle handle;
        return verified_spectrum::run([&](int n, double* matrix, double* values) {
            Device<double> a(static_cast<std::size_t>(n) * n), w(n);
            Device<int> info(1);
            a.put(matrix);
#if defined(__HIP_PLATFORM_AMD__)
            Device<double> e(n);
            check(rocsolver_dsyevd(handle.raw, rocblas_evect_original, rocblas_fill_lower, n,
                                   a.data, n, w.data, e.data, info.data), "rocsolver_dsyevd");
            check(hipDeviceSynchronize(), "SYEVD synchronization");
#else
            int length = 0;
            check(cusolverDnDsyevd_bufferSize(handle.raw, CUSOLVER_EIG_MODE_VECTOR,
                                              CUBLAS_FILL_MODE_LOWER, n, a.data,
                                              n, w.data, &length), "SYEVD workspace");
            if (length < 0) throw std::runtime_error("negative SYEVD workspace");
            Device<double> work(std::max(1, length));
            check(cusolverDnDsyevd(handle.raw, CUSOLVER_EIG_MODE_VECTOR,
                                   CUBLAS_FILL_MODE_LOWER, n, a.data, n, w.data,
                                   work.data, length, info.data), "cusolverDnDsyevd");
            check(cudaDeviceSynchronize(), "SYEVD synchronization");
#endif
            int status = -1;
            info.get(&status);
            if (status != 0) throw std::runtime_error("SYEVD info != 0");
            w.get(values);
            a.get(matrix);
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

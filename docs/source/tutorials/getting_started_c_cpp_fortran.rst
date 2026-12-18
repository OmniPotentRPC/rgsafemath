=================================================
Getting started with C11, C++20, and Fortran 2008
=================================================


``rgsafemath`` ships one stable C11 ABI
(``include/rgsafemath.h``), a C++20 header with inline FP-contraction-guarded accumulators (``include/rgsafemath.hpp``),
and a Fortran 2008 ``iso_c_binding`` module (``fortran/src/rgsafemath.f90``).

Building with CMake or Meson
----------------------------

.. code:: bash

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure

.. code:: bash

    meson setup build --buildtype=release
    meson compile -C build
    meson test -C build --print-errorlogs

C11 example
-----------

.. code:: c

    #include "rgsafemath.h"
    #include <assert.h>

    int main(void) {
        assert(rgsafemath_verify_no_fp_contraction() == 1);
        const double xs[4] = {1.0e16, 1.0, -1.0e16, 2.0};
        assert(rgsafemath_sum2(xs, 4) == 3.0);
        return 0;
    }

C++20 example
-------------

C++20 ``std::span`` overloads cover reductions (``sum2``, ``dot2``,
``ozaki2_dot``, ``repro_sum``,
``repro_dot``), all seven batched SIMD slices (``exp_certified_slice``, ``erfcx_certified_slice``, ``phi1_certified_slice``, ``phi2_certified_slice``, ``sinpi_certified_slice``, ``cospi_certified_slice``, ``sincospi_certified_slice``), and the Kahan/SIAM vector and matrix kernels (``angle_rad``,
``welford_variance_pop``, ``ruiz_equilibrate``, ``mgs2_reorthogonalize``), alongside
scalar helpers such as ``solve_quadratic_real``.

.. code:: cpp

    #include "rgsafemath.hpp"

    #include <array>
    #include <span>

    int main() {
        const std::array<double, 4> xs{1.0e16, 1.0, -1.0e16, 2.0};
        const std::span<const double> xspan{xs};
        if (rgsafemath::sum2(xspan) != 3.0) {
            return 1;
        }

        const std::array<double, 2> ang{0.0, 0.5};
        std::array<double, 2> erfcx{};
        std::array<double, 2> s{};
        std::array<double, 2> c{};
        rgsafemath::erfcx_certified_slice(std::span<const double>{ang}, std::span<double>{erfcx});
        rgsafemath::sincospi_certified_slice(
            std::span<const double>{ang}, std::span<double>{s}, std::span<double>{c});

        const auto roots = rgsafemath::solve_quadratic_real(1.0, -3.0, 2.0);
        if (!roots || roots->first != 1.0 || roots->second != 2.0) {
            return 1;
        }
        const std::array<double, 2> u{1.0, 0.0};
        const std::array<double, 2> v{0.0, 1.0};
        const double theta = rgsafemath::angle_rad(std::span<const double>{u}, std::span<const double>{v});
        const auto stats = rgsafemath::welford_variance_pop(xspan);
        if (erfcx[0] < 0.999 || s[1] < 0.999 || c[1] > 0.001 || c[1] < -0.001) {
            return 1;
        }
        if (theta < 1.5 || theta > 1.6 || !(stats.mean > 0.0) || stats.var_pop < 0.0) {
            return 1;
        }
        return 0;
    }

Runtime topology and exact-GEMM policy
--------------------------------------

``rgsafemath_hardware_topology`` fills ``rgsafemath_hardware_topology_t``.
``source`` is 0 for the compile-time snapshot, 1 for sysfs, and 2 for hwloc.
``simd_flags`` bit0 is AVX-512F, bit1 AVX-512 VNNI, bit2 AVX2, bit3 FMA, and bit4
NEON.
``rgsafemath_dispatcher_set_policy(policy, beta)`` takes 0 (analytical), 1
(Bayesian LCB; ``beta`` must be finite and nonnegative), or 2 (Thompson, seed
``0x5A17C0DE``).
``rgsafemath_dispatcher_reset`` restores the hardware prior.
``rgsafemath_exact_gemm`` backend 0 is ``RGSAFEMATH_EXACT_GEMM_AUTO``, which uses
that dispatcher when the C library is built with ``std``.

Fortran 2008 example
--------------------

The Fortran module wraps EFT reductions, batched SIMD
elementary/special slices (``exp_certified_slice``, ``sincospi_certified_slice``, ``erfcx_certified_slice``, ``sinhc_pair_certified``), the reproducible sum (``repro_sum``), and the exact dot (``repro_dot``), plus core Kahan/SIAM
primitives (``solve_quadratic_real``, ``blue_norm2``, ``safe_givens``,
``comp_horner``, ``comp_clenshaw``).
When embedding ``rgsafemath`` as a Meson subproject, pass
``-Dwith_par=false`` and depend on ``rgsafemath_dep`` and ``rgsafemath_f90_dep``.

.. code:: fortran

    program demo
      use rgsafemath
      implicit none
      real(wp) :: xs(4) = [1.0e16_wp, 1.0_wp, -1.0e16_wp, 2.0_wp]
      real(wp) :: ang(2) = [0.25_wp, 0.5_wp], s(2), c(2)
      if (.not. verify_no_fp_contraction()) error stop "FP contract broken"
      call sincospi_certified_slice(ang, s, c)
      print *, "sum2 =", sum2(xs), "sinpi(0.5) =", s(2)
    end program demo

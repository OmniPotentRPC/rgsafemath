=================================================
Getting started with C11, C++20, and Fortran 2008
=================================================


.. contents::

``rgsafemath`` ships one stable C11 ABI (``include/rgsafemath.h``), a C++20 header with inline FP-contraction-guarded accumulators (``include/rgsafemath.hpp``), and a Fortran 2008 ``iso_c_binding`` module (``fortran/src/rgsafemath.f90``).

1 Building with CMake or Meson
------------------------------

.. code:: bash

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure

.. code:: bash

    meson setup build --buildtype=release
    meson compile -C build
    meson test -C build --print-errorlogs

2 C11 example
-------------

.. code:: c

    #include "rgsafemath.h"
    #include <assert.h>

    int main(void) {
        assert(rgsafemath_verify_no_fp_contraction() == 1);
        const double xs[4] = {1.0e16, 1.0, -1.0e16, 2.0};
        assert(rgsafemath_sum2(xs, 4) == 3.0);
        return 0;
    }

3 C++20 example
---------------

.. code:: cpp

    #include "rgsafemath.hpp"
    #include <vector>

    int main() {
        rgsafemath::Sum2 acc;
        for (double v : {1.0e16, 1.0, -1.0e16, 2.0}) {
            acc.add(v);
        }
        return acc.value() == 3.0 ? 0 : 1;
    }

4 Fortran 2008 example
----------------------

.. code:: fortran

    program demo
      use rgsafemath
      implicit none
      real(wp) :: xs(4) = [1.0e16_wp, 1.0_wp, -1.0e16_wp, 2.0_wp]
      if (.not. verify_no_fp_contraction()) error stop "FP contract broken"
      print *, "sum2 =", sum2(xs)
    end program demo

=================================================
Getting started with C11, C++20, and Fortran 2008
=================================================


``rgsafemath`` ships a stable C11 ABI in ``include/rgsafemath.h``.
The C++20 header ``include/rgsafemath.hpp`` adds guarded inline accumulators.
Fortran 2008 bindings live in ``fortran/src/rgsafemath.f90`` via ``iso_c_binding``.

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

C++20 ``std::span`` overloads cover ``sum2``, ``dot2``, and ``ozaki2_dot``.
Reproducible reductions include ``repro_sum`` and ``repro_dot``.
All eight batched SIMD slices also have ``std::span`` overloads.
Exponential slices are ``exp_certified_slice`` and ``erfcx_certified_slice``.
The logarithm slice is ``ln_certified_slice``.
``ln_fast_slice`` is optional.
Integrator slices are ``phi1_certified_slice`` and ``phi2_certified_slice``.
Trig slices are ``sinpi_certified_slice`` and ``cospi_certified_slice``.
Combined trig uses ``sincospi_certified_slice``.
Kahan/SIAM vector helpers cover ``angle_rad`` and ``welford_variance_pop``.
Matrix helpers cover ``ruiz_equilibrate`` and ``mgs2_reorthogonalize``.
Zero-copy column-major
``_cm`` entry points include ``gemv_dot2_cm``, ``gemm_dot2_cm``, ``ozaki2_gemm_cm``, ``gemm_exact_residual_cm``,
``exact_gemm_cm``, ``goal_cert_gp_posterior_cm``, ``goal_cert_pcg_refine_cm``, and
``ruiz_equilibrate_cm``.
They are used directly by ``include/rgsafemath_eigen.hpp``.
Scalar helpers such as ``solve_quadratic_real`` are also provided.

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
``simd_flags`` bit0 is AVX-512F, bit1 AVX-512 VNNI, bit2 AVX2, bit3 FMA, bit4
NEON, and bit5 simd128.
``rgsafemath_dispatcher_set_policy(policy, beta)`` takes 0 (analytical), 1
(Bayesian LCB; ``beta`` must be finite and nonnegative), or 2 (Thompson, seed
``0x5A17C0DE``).
``rgsafemath_dispatcher_reset`` restores the hardware prior.
``rgsafemath_exact_gemm`` backend 0 is ``RGSAFEMATH_EXACT_GEMM_AUTO``, which uses
that dispatcher when the C library is built with ``std``.

Fortran 2008 example
--------------------

The Fortran module wraps EFT reductions, ``repro_sum``, and ``repro_dot``.
Native column-major matrix routines (``gemv_dot2``, ``gemm_dot2``,
``ozaki2_gemm``, ``gemm_exact_residual``, ``exact_gemm``,
``ruiz_equilibrate``) call the zero-copy ``_cm`` C ABI directly without transposing
arrays.
Batched SIMD slices include ``exp_certified_slice``.
They also include ``ln_certified_slice``, ``ln_fast_slice``, and
``erfcx_certified_slice``.
Also wrapped are ``sincospi_certified_slice`` and ``sinhc_pair_certified``.
Core Kahan/SIAM helpers include ``solve_quadratic_real`` and ``blue_norm2``.
It also wraps ``safe_givens``, ``comp_horner``, and ``comp_clenshaw``.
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

WebAssembly transports
----------------------

The in-process mailbox under ``wasm/mpi`` and ``wasm/ucx`` is not host OpenMPI and
not host UCX.
One rank and four ranks both run under Node.
Four ranks need an Emscripten pthread build.
The four contributions ``1e16``, ``1``, ``-1e16``, and ``5`` reduce to 6.
Highway's EMU128 target compiles with ``em++`` and runs the same kernels in that
module.
Headless Chrome on SwiftShader returns 8 from ``sum2`` of the length-24
cancellation tile.
LFortran 0.71.0 registers the wasm32 and wasm64 targets.
``lfortran --target=wasm32-unknown-emscripten`` compiles three sources.
The interface is ``fortran/src/rgsafemath_ffi.f90``.
The module is ``fortran/src/rgsafemath.f90``.
The test is ``fortran/test/test_rgsafemath.f90``.
``emcc`` links those objects with ``lfortran_runtime_wasm_emcc.o`` and the
``wasm32-unknown-emscripten`` ``librgsafemath.a``.
Node prints ``Fortran rgsafemath tests PASSED``.
The Pyodide CI job installs LFortran 0.71.0 from conda-forge.
It then runs ``scripts/check_wasm_abi.sh``.
That script requires the same passing Node line.
``--backend=wasm`` compiles the interface and warns that ``c_ptr`` is unsupported.
That backend rejects ``rgsafemath.f90`` because ``c_size_t`` is ``integer(8)`` where
it expects ``integer(4)``, so the test is the emscripten module.
Distro LFortran 0.30.0 still registers only x86 and x86-64.
Cap'n Proto 1.1.0 is built with em++ for wasm32-unknown-emscripten.
Node runs the existing Cap'n Proto test against that library.
The forward and reverse ReproAcc merges match the native bits.
The JAX driver builds an XLA FFI call frame and calls each CPU handler.
That run is the handler ABI, not a JAX runtime.
The handler results match native rgsafemath.
The CUDA FFI sources stay refused.
The Torch CPU kernels run through a shim of the PyTorch 2.16 stable ABI.
The shim prints ``note stable ABI shim; libtorch did not run``.
The CUDA registrations are not compiled.
Each CPU kernel matches native rgsafemath.
The gpridge benchmark runs on the WebAssembly CPU.
``scripts/bench_gpridge_wasm.sh`` compiles the blocked Cholesky with a CPU
implementation of the ``cudaMalloc``, ``cudaMemcpy2D``, ``cublasDgemm_v2``, and
``cublasGemmStridedBatchedEx`` calls that source makes, and it links the training
product statically.
The host binary is that same CPU source.
For ``M=16`` (``N=400``) the factor and the weights match.
The JSON backend is ``webassembly-cpu``.
The benchmark launches the CPU source only.

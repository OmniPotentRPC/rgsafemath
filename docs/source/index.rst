==========
rgsafemath
==========


.. raw:: html

   <div class="rgsm-hero">
     <img class="rgsm-hero-logo rgsm-hero-logo-dark" src="_static/logo-dark.svg" alt="rgsafemath -- Certified Numerical Kernels" />
     <img class="rgsm-hero-logo rgsm-hero-logo-light" src="_static/logo-light.svg" alt="rgsafemath -- Certified Numerical Kernels" />
     <p class="rgsm-hero-lead">
       Certified IEEE-754 numerical kernels from one zero-dependency <code>no_std</code> Rust core:
       zero-FP64-loop <code>Q16.112</code> Ozaki Scheme II CRT GEMM and Cholesky across 8 CPU/GPU architectures,
       rank-invariant <code>ReproAcc</code> reductions, 216-bit-audited Sollya/AAA-Mobius special functions,
       and Kahan/SIAM safety primitives, with full polyglot parity across Rust, C11, C++20, Fortran 2008, and Python (SIMD slices, Kahan/SIAM, PEP 561 typing), plus CUDA and HIP.
     </p>
     <div class="rgsm-hero-pills">
       <span>v0.6.0</span>
       <span>8 Archs / 0-Bit Diff</span>
       <span>Q16.112 Barrett CRT</span>
       <span>no_std + C/C++/Fortran/Python</span>
       <span>Zero Telemetry</span>
     </div>
     <div class="rgsm-hero-actions">
       <a class="rgsm-btn rgsm-btn-primary" href="explanation/ozaki_and_hardware.html">Ozaki-II &amp; Hardware FAQ</a>
       <a class="rgsm-btn rgsm-btn-ghost" href="tutorials/getting_started_rust.html">Get Started</a>
       <a class="rgsm-btn rgsm-btn-ghost" href="reference/kernels.html">Kernel Benchmarks</a>
     </div>
   </div>

   <div class="rgsm-metrics" aria-label="Verified performance and certification highlights">
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">0 bits</div>
       <div class="rgsm-metric-label">Cross-Vendor Parity</div>
       <div class="rgsm-metric-sub">Identical FNV-1a hashes across 8 archs &amp; 3 vendors (17 configs)</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">22-41x</div>
       <div class="rgsm-metric-label">1:64-FP64 GPU Speedup</div>
       <div class="rgsm-metric-sub">L40S (27.5-34.6 TF/s) &amp; RTX 5070 (14.6-19.8 TF/s); 12.5-16.9x GFLOP/J</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">&lt;= 0.94 ULP</div>
       <div class="rgsm-metric-label">216-Bit Audited Kernels</div>
       <div class="rgsm-metric-sub">17 no_std elementary &amp; special functions; 0.507 ULP Mobius erfcx</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">21 repos</div>
       <div class="rgsm-metric-label">Production Ecosystem</div>
       <div class="rgsm-metric-sub">18 Rust crates &amp; 3 C++/Meson physics engines verified on Slurm</div>
     </div>
   </div>

Full polyglot parity: Rust, C11, C++20, Fortran 2008, and Python share the
kernel families, including Python SIMD slices, Kahan/SIAM primitives, and PEP
561 typing.

Direct answers to common questions
----------------------------------

Evaluating ``rgsafemath`` against vanilla Ozaki Scheme II or 1:64-FP64 AI GPUs?
Read the full breakdown in :doc:`explanation/ozaki_and_hardware`, or
jump directly to any question:

.. raw:: html

   <div class="rgsm-qa-grid">
     <a class="rgsm-qa-card" href="explanation/ozaki_and_hardware.html#ozaki-diff">
       <p class="rgsm-qa-q">How is this different from standard Ozaki Scheme II?</p>
       <p class="rgsm-qa-a">Replaces FP64 CRT loops with a zero-FP64, zero-division 128-bit <code>Q16.112</code> 39-bit Barrett CRT, adds overflow-free Cauchy-Schwarz L2 scaling (+8.59 bits) and Kahan NaN/interval/split guards, and reaches 0-bit parity across 8 architectures.</p>
     </a>
     <a class="rgsm-qa-card" href="explanation/ozaki_and_hardware.html#two-buckets">
       <p class="rgsm-qa-q">Is rgsafemath just FP64 emulation?</p>
       <p class="rgsm-qa-a">No. Six of seven layers run natively (SIMD EFTs, <code>ReproAcc</code>, &lt;1 ULP special functions, Kahan/SIAM <code>siam.rs</code>, intervals, MPI/UCX/ML bindings). Layer 7 also beats software FP64 double-double on A100 (2.69x) and MI210 (1.64x).</p>
     </a>
     <a class="rgsm-qa-card" href="explanation/ozaki_and_hardware.html#hardware-instructions">
       <p class="rgsm-qa-q">What instructions beyond MMA are supported?</p>
       <p class="rgsm-qa-a">NVIDIA <code>IMMA</code>, AMD <code>MFMA</code>, Intel Xeon <strong>AMX</strong> (<code>_tile_dpbssd</code>), AMD Zen 5 <strong>VNNI</strong> (<code>vpdpbusd</code>), AVX-512F/AVX2 <code>vpmuludq</code>, INT32/64 Barrett39 &amp; <code>ReproAcc</code> limbs, FP32 <code>__fmaf_rn</code> L2 scaling, and blocked Cholesky.</p>
     </a>
     <a class="rgsm-qa-card" href="explanation/ozaki_and_hardware.html#hardware-instructions">
       <p class="rgsm-qa-q">Are vector special functions INT8-emulated on L40S?</p>
       <p class="rgsm-qa-a">No (explicit caveat). <code>erfcx</code>, <code>exp</code>, <code>lambert_w</code>, <code>phi1/2</code>, and <code>sum2</code>/<code>dot2</code> run explicit non-contracted FP64 (<code>--fmad=false</code>) on GPU and SIMD/Highway on CPU to guarantee 0-bit CPU == GPU determinism and &lt; 0.5-1 ULP.</p>
     </a>
   </div>

Seven-layer architecture
------------------------

Every kernel is audited against 210--256-bit ``mpmath`` / MPFR or an
infinite-precision dyadic-rational oracle and guarded at runtime and in CI
against silent floating-point contraction (``-ffp-contract=fast``, ``-ffast-math``).

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: 1. SIMD EFT & Google Highway
      :link: reference/kernels
      :link-type: doc

      AVX-512F, AVX2+FMA, NEON, and single-source Google Highway
      (SSE4..SVE2/RVV). ``sum2`` reaches **11.08 Gelem/s** (3.93x faster than
      plain scalar at 106-bit precision).

   .. grid-item-card:: 2. Rank-Invariant ReproAcc
      :link: howto/hpc_mpi_ucx_capnp
      :link-type: doc

      552-byte ``no_std``, ``#[repr(C)]`` 67-limb radix-:math:`2^{32}`
      superaccumulator. The v0.4.0 AVX-512F path measured **2.00 Gelem/s**.
      ``repro_sum`` is that finite sum. ``repro_dot`` is the exact
      full-exponent dot. MPI, PMPI, UCX, and Cap'n Proto stay bit-identical
      for ``repro_sum``.

   .. grid-item-card:: 3. Sollya & AAA-Mobius Special Fns
      :link: reference/kernels
      :link-type: doc

      17 ``no_std`` kernels audited on the compiled ``.so``: ``erfcx``
      (0.507 ULP, 11.45 ns/call), ``exp`` (0.501 ULP), ``lambert_w0/wm1``,
      ``phi1/2``, ``sinpi/cospi``, ``log_sum_exp``.

   .. grid-item-card:: 4. Kahan / SIAM Safety (siam.rs)
      :link: explanation/ozaki_and_hardware
      :link-type: doc

      256-bit MPFR-verified ``solve_quadratic_real``, ``kahan_triangle_area``,
      ``angle_rad``, ``welford_stats``, ``comp_horner``, ``log1mexp``,
      ``mgs2_reorthogonalize``, and ``ruiz_equilibrate``.

   .. grid-item-card:: 5. Intervals & Dyadic Oracle
      :link: explanation/architecture_and_math
      :link-type: doc

      Tight 1 ULP finite ``Interval`` (``+``, ``-``, ``*``, ``div_scalar``,
      ``square``) on AVX-512F, portable, and ``no_std`` builds, plus
      ``ErrorClass`` budgets and ``exact_sum_f64`` / ``exact_dot_f64``.

   .. grid-item-card:: 6. Q16.112 Multi-Vendor GEMM & Cholesky
      :link: explanation/ozaki_and_hardware
      :link-type: doc

      CUDA IMMA, HIP MFMA, Intel AMX, Zen 5 VNNI, and CPU 6x21-bit CRT.
      **50.3-67.3 TF/s** on H100, **22-41x** on L40S/RTX 5070, **3.17-3.53x**
      GPU-resident GP Cholesky, 0-bit diff across 8 archs.

Quickstart
----------

.. tab-set::

   .. tab-item:: Rust

      .. code-block:: rust

         use rgsafemath_core::{dot2, ozaki2_gemm, repro_sum, sum2, verify_no_fp_contraction, OzakiMode};

         assert!(verify_no_fp_contraction());
         let x = [1.0e16, 1.0, -1.0e16, 2.0];
         assert_eq!(sum2(&x), 3.0);
         assert_eq!(repro_sum(&x), 3.0);
         assert_eq!(dot2(&x, &[1.0, 3.0, 1.0, 2.0]), 7.0);

         let res = ozaki2_gemm(
             &[1.0e16, 1.0, 2.0, 3.0],
             &[1.0, 0.0, -1.0e16, 1.0],
             2, 2, 2,
             OzakiMode::Certified,
         );
         assert!(res.value[0].abs() <= res.abs_bound.as_ref().unwrap()[0]);

   .. tab-item:: Python

      .. code-block:: python

         import numpy as np
         import rgsafemath as sm

         assert sm.verify_no_fp_contraction()
         x = np.array([1e16, 1.0, -1e16, 2.0])
         y = np.array([1.0, 3.0, 1.0, 2.0])
         assert sm.sum2(x) == 3.0
         assert sm.repro_sum(x) == 3.0
         assert sm.dot2(x, y) == 7.0
         c, bound = sm.ozaki2_gemm(np.eye(4), np.eye(4), certified=True)

   .. tab-item:: C / C++20 / Fortran

      .. code-block:: bash

         # Build C11 ABI, C++20 Eigen3/Highway wrappers, and Fortran 2008 module
         cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
               -DRGSAFEMATH_WITH_HIGHWAY=ON
         cmake --build build && ctest --test-dir build
         # Or via Meson:
         meson setup build --buildtype=release -Dwith_highway=auto
         meson compile -C build && meson test -C build

Documentation map
-----------------

.. toctree::
   :maxdepth: 2
   :caption: Explanation

   explanation/ozaki_and_hardware
   explanation/architecture_and_math

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/getting_started_rust
   tutorials/getting_started_python
   tutorials/getting_started_c_cpp_fortran

.. toctree::
   :maxdepth: 2
   :caption: How-to guides

   howto/fp_contraction_guards
   howto/hpc_mpi_ucx_capnp
   howto/ml_compiler_ad_integrations

.. toctree::
   :maxdepth: 2
   :caption: Reference

   reference/kernels
   reference/bibliography

.. toctree::
   :maxdepth: 1
   :caption: Project

   citation
   stats

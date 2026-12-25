==========
rgsafemath
==========


.. raw:: html

   <div class="rgsm-hero">
     <img class="rgsm-hero-logo rgsm-hero-logo-dark" src="_static/logo-dark.svg" alt="rgsafemath -- Certified Numerical Kernels" />
     <img class="rgsm-hero-logo rgsm-hero-logo-light" src="_static/logo-light.svg" alt="rgsafemath -- Certified Numerical Kernels" />
     <p class="rgsm-hero-lead">
       Certified IEEE-754 numerical kernels from one zero-dependency <code>no_std</code> Rust core,
       with 0-bit parity across 8 CPU/GPU architectures and Rust, C11, C++20, Fortran 2008, and Python bindings.
       v0.7.0 adds correctly rounded exact GEMM (<code>gemm_exact_residual</code>, <code>exact_gemm</code>, <code>OrderedF64</code>),
       goal-certified Cholesky posteriors, single-pass <code>ReproAcc</code> that beats Neal's xsum,
       <code>HardwareTopology</code> plus an online Bayesian dispatcher, NVRTC JIT,
       and strict-device JAX CUDA XLA FFI / PyTorch zero-host-copy.
     </p>
     <div class="rgsm-hero-pills">
       <span>v0.13.0</span>
       <span>8 Archs / 0-Bit Diff</span>
       <span>Exact GEMM + Goal Cert</span>
       <span>ReproAcc Beats xsum</span>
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
       <div class="rgsm-metric-value">161.4 ms</div>
       <div class="rgsm-metric-label">N=8192 Goal-Cert Cholesky</div>
       <div class="rgsm-metric-sub">RTX 5070 <code>goal_cert_crt_pcg</code> 161.4 ms; Q16.112 s=14 167.4 ms (2.76x vs cuSOLVER 461.3 ms) vs GEMMul8 s=14 fast 189.9 ms</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">8.07x</div>
       <div class="rgsm-metric-label">ReproAcc vs xsum_large</div>
       <div class="rgsm-metric-sub">Up to 10.81x vs <code>xsum_small</code>; bit-exact on all 5 Ryzen 9 9950X distributions at N=10^6</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">49x-86x</div>
       <div class="rgsm-metric-label">Cauchy-Schwarz s=12</div>
       <div class="rgsm-metric-sub">Posterior-mean error 5.864e-13, 2.022e-13, and 7.371e-12 at N=1040, 2048, and 4096; 1.157e-12 at N=8192</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">3.49x</div>
       <div class="rgsm-metric-label">NVRTC GPU Bandit</div>
       <div class="rgsm-metric-sub">Warm quantize 1.83x-1.89x vs AOT; 18-arm bandit 1.87x, 2.67x, and 3.49x vs default tile</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">22-41x</div>
       <div class="rgsm-metric-label">1:64-FP64 GPU Speedup</div>
       <div class="rgsm-metric-sub">L40S (27.5-34.6 TF/s) &amp; RTX 5070 (14.6-19.8 TF/s); 12.5-16.9x GFLOP/J</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">0.519 ULP</div>
       <div class="rgsm-metric-label">Largest Error Found</div>
       <div class="rgsm-metric-sub">28 no_std elementary, special &amp; statistics functions, each searched with 10^7 to 10^8 random inputs per interval and checked against 256-bit mpmath</div>
     </div>
     <div class="rgsm-metric-card">
       <div class="rgsm-metric-value">21 repos</div>
       <div class="rgsm-metric-label">Production Ecosystem</div>
       <div class="rgsm-metric-sub">18 Rust crates &amp; 3 C++/Meson physics engines verified on Slurm</div>
     </div>
   </div>

Rust, C11, C++20, and Python export the kernel families.
The functions of ``statistics`` and the Cholesky factor are in Rust, C11, and
C++20.
Fortran 2008 binds the same names where a wrapper exists.
Python adds PEP 561 typing.
The same extension builds for Pyodide as a PyEmscripten wheel.
The core library also builds for ``wasm32-unknown-unknown``.

Direct answers to common questions
----------------------------------

Evaluating ``rgsafemath`` against Ozaki Scheme II or 1:64-FP64 AI GPUs?
See :doc:`explanation/ozaki_and_hardware` or pick a question below.

.. raw:: html

   <div class="rgsm-qa-grid">
     <a class="rgsm-qa-card" href="explanation/ozaki_and_hardware.html#ozaki-diff">
       <p class="rgsm-qa-q">How is this different from standard Ozaki Scheme II?</p>
       <p class="rgsm-qa-a">Replaces FP64 CRT loops with a zero-FP64, zero-division 128-bit <code>Q16.112</code> 39-bit Barrett CRT, adds overflow-free Cauchy-Schwarz L2 scaling (+8.59 bits) and Kahan NaN/interval/split guards, and reaches 0-bit parity across 8 architectures. Certified Cauchy-Schwarz s=12 cuts posterior-mean error 49x-86x (5.864e-13, 2.022e-13, 7.371e-12 at N=1040, 2048, 4096; 1.157e-12 at N=8192).</p>
     </a>
     <a class="rgsm-qa-card" href="explanation/ozaki_and_hardware.html#two-buckets">
       <p class="rgsm-qa-q">Is rgsafemath just FP64 emulation?</p>
       <p class="rgsm-qa-a">No. Six of seven layers run natively (SIMD EFTs, <code>ReproAcc</code>, special functions, Kahan/SIAM <code>siam.rs</code>, intervals, MPI/UCX/ML bindings). Layer 7 also beats software FP64 double-double on A100 (2.69x) and MI210 (1.64x).</p>
     </a>
     <a class="rgsm-qa-card" href="explanation/ozaki_and_hardware.html#hardware-instructions">
       <p class="rgsm-qa-q">What instructions beyond MMA are supported?</p>
       <p class="rgsm-qa-a">NVIDIA <code>IMMA</code>, AMD <code>MFMA</code>, Intel Xeon <strong>AMX</strong> (<code>_tile_dpbssd</code>), AMD Zen 5 <strong>VNNI</strong> (<code>vpdpbusd</code>), AVX-512F/AVX2 <code>vpmuludq</code>, INT32/64 Barrett39 &amp; <code>ReproAcc</code> limbs, FP32 <code>__fmaf_rn</code> L2 scaling, and blocked Cholesky.</p>
     </a>
     <a class="rgsm-qa-card" href="explanation/ozaki_and_hardware.html#hardware-instructions">
       <p class="rgsm-qa-q">Are vector special functions INT8-emulated on L40S?</p>
       <p class="rgsm-qa-a">No. <code>erfcx</code>, its derivative, <code>sum2</code> and <code>dot2</code> run on the FP64 units of the GPU without contraction (<code>--fmad=false</code>). <code>erfcx</code> and its derivative return the bits of the CPU kernels. The other special functions run on the CPU, with SIMD or Google Highway.</p>
     </a>
     <a class="rgsm-qa-card" href="reference/kernels.html">
       <p class="rgsm-qa-q">How does this compare with CUB gpu_to_gpu, vanilla xsum, and GEMMul8?</p>
       <p class="rgsm-qa-a">On adversarial cancellation at N=1e5, 1e6, and 1e7, CUB <code>DeviceReduce::Sum</code> with <code>determinism::gpu_to_gpu</code> cancels to bits 0 (absolute error 1e16), while <code>ReproAcc</code> stays at 0 ULP and order-invariant. On a Ryzen 9 9950X, single-pass <code>ReproAcc</code> matches Neal's xsum bit for bit on all 5 distributions, up to 8.07x vs <code>xsum_large</code> and 10.81x vs <code>xsum_small</code>. At N=8192 on RTX 5070, <code>goal_cert_crt_pcg</code> (161.4 ms) and Q16.112 s=14 (167.4 ms) beat GEMMul8 s=14 fast (189.9 ms) and cuSOLVER FP64 (461.3 ms).</p>
     </a>
   </div>

Seven-layer architecture
------------------------

Every kernel is audited against 210--256-bit ``mpmath`` or MPFR.
Reductions are also checked against an exact dyadic-rational oracle.
Runtime and CI guards reject ``-ffp-contract=fast`` and ``-ffast-math``.

v0.7.0 adds exact GEMM, ordered reductions, and runtime topology.
It also adds an online Bayesian dispatcher and NVRTC runtime JIT.
JAX CUDA XLA FFI and PyTorch enforce strict-device zero-host-copy.
On RTX 5070 at N=8192, ``goal_cert_crt_pcg`` finishes in 161.4 ms (161.415 ms).
Q16.112 s=14 takes 167.4 ms, 2.76x faster than cuSOLVER FP64 (461.3 ms).
GEMMul8 s=14 fast takes 189.9 ms (189.884 ms) on the same problem.
Single-pass ``ReproAcc`` beats Neal's xsum on all 5 Ryzen 9 9950X cases.
It reaches 8.07x vs ``xsum_large`` and 10.81x vs ``xsum_small``, bit-exact.
Certified Cauchy-Schwarz s=12 cuts posterior-mean error by 49x-86x.
Errors drop to 5.864e-13, 2.022e-13, and 7.371e-12 at N=1040, 2048, 4096.
At N=8192, Q16.112 s=12 reaches 1.157e-12 posterior-mean error.
Warm NVRTC quantize is 1.83x-1.89x faster, and the GPU bandit hits 3.49x.
CUB ``gpu_to_gpu`` cancels to 0 (1e16 error) on adversarial cancellation.
GPU ``ReproAcc`` stays at 0 ULP and order-invariant at N=1e5, 1e6, 1e7.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: 1. SIMD EFT & Google Highway
      :link: reference/kernels
      :link-type: doc

      AVX-512F, AVX2+FMA, NEON, and single-source Google Highway
      (SSE2 to AVX-512, NEON, SVE). ``sum2`` reaches **11.08 Gelem/s** (3.93x faster than
      plain scalar at 106-bit precision).

   .. grid-item-card:: 2. CPU Ozaki-II CRT (6x21-bit)
      :link: explanation/architecture_and_math
      :link-type: doc

      Power-of-two row/column scaling and AVX-512F 4x16 / AVX2 4x8
      ``vpmuludq`` microkernels over six 21-bit primes with zero inner-loop
      divisions and entrywise ``OzakiMode::Certified`` error bounds.

   .. grid-item-card:: 3. Sollya & AAA-Mobius Special Fns
      :link: reference/kernels
      :link-type: doc

      ``no_std`` kernels searched for their worst inputs: ``erfcx``
      (0.510 ULP; slice 6.7 ns per value), ``exp`` (0.502 ULP; 0.53 ns),
      ``ln``, ``erf``, ``lambert_w0/wm1``, ``phi1/2``, ``sinpi/cospi``,
      ``log_sum_exp``.

   .. grid-item-card:: 4. Tight 1-ULP Intervals & Dyadic Oracle
      :link: explanation/architecture_and_math
      :link-type: doc

      Tight 1-ULP finite ``Interval`` (``add_interval``, ``sub_interval``,
      ``mul_interval``, ``div_scalar``, ``square``) on AVX-512F, portable,
      and ``no_std`` builds, plus ``ErrorClass`` budgets and
      ``exact_sum_f64`` / ``exact_dot_f64``.

   .. grid-item-card:: 5. Rank-Invariant ReproAcc (Beats xsum)
      :link: howto/hpc_mpi_ucx_capnp
      :link-type: doc

      552-byte ``no_std``, ``#[repr(C)]`` 67-limb radix-:math:`2^{32}`
      superaccumulator. Beats Neal's ``xsum_large`` (up to **8.07x**) and
      ``xsum_small`` (up to **10.81x**), bit-exact across MPI, PMPI, UCX,
      and Cap'n Proto.

   .. grid-item-card:: 6. Kahan / SIAM Safety (siam.rs)
      :link: explanation/ozaki_and_hardware
      :link-type: doc

      256-bit MPFR-verified ``solve_quadratic_real``, ``kahan_triangle_area``,
      ``angle_rad``, ``welford_stats``, ``comp_horner``, ``log1mexp``,
      ``mgs2_reorthogonalize``, and ``ruiz_equilibrate``.

   .. grid-item-card:: 7. Q16.112 Multi-Vendor GEMM & Cholesky
      :link: explanation/ozaki_and_hardware
      :link-type: doc

      CUDA IMMA, HIP MFMA, Intel AMX, and Zen 5 VNNI with 0-bit diff across
      8 archs. **50.3-67.3 TF/s** on H100, **22-41x** on L40S/RTX 5070, and
      RTX 5070 N=8192 Cholesky in **161.4 ms** (goal-cert) / **167.4 ms**
      (s=14, **2.76x** vs cuSOLVER).

   .. grid-item-card:: v0.7.0: Exact GEMM, OrderedF64 & Goal Cert
      :link: tutorials/getting_started_rust
      :link-type: doc

      Single-rounding ``gemm_exact_residual`` (``C - A*B``), ``exact_gemm`` /
      ``exact_gemm_dispatch`` (``ExactGemmSelect::Auto``), opt-in
      ``OrderedF64`` (``RGO1`` wire), and ``goal_cert_gp_posterior`` /
      ``goal_cert_pcg_refine``.

   .. grid-item-card:: v0.7.0: Topology, Bandit, NVRTC & ML
      :link: howto/ml_compiler_ad_integrations
      :link-type: doc

      ``HardwareTopology`` (hwloc/sysfs) + online ``BayesianDispatcher``
      (LCB, ``beta = 0.25``). NVRTC runtime JIT (**1.83-1.89x** quantize,
      **3.49x** GPU bandit) and strict-device JAX CUDA XLA FFI / PyTorch
      zero-host-copy.

Quickstart
----------

.. tab-set::

   .. tab-item:: Rust

      .. code-block:: rust

         use rgsafemath_core::{dot2, gemm_exact_residual, ozaki2_gemm, repro_sum, sum2, verify_no_fp_contraction, OzakiMode};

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

         let mut residual = [0.0; 4];
         gemm_exact_residual(
             &[1.0, 0.0, 0.0, 1.0],
             &[1.0e16, 1.0, 2.0, 3.0],
             &[1.0e16, 1.0, 2.0, 3.0],
             2, 2, 2,
             &mut residual,
         ).unwrap();
         assert_eq!(residual, [0.0, 0.0, 0.0, 0.0]);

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
         eye = np.eye(2)
         a = np.array([[1.0e16, 1.0], [2.0, 3.0]])
         assert np.all(sm.gemm_exact_residual(eye, a, a) == 0.0)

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
   explanation/dtype_policy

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
   howto/stackhands_hpc
   howto/ml_compiler_ad_integrations
   howto/pytorch_after_torchscript
   howto/binary128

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

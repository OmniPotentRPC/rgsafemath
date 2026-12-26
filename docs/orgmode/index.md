# rgsafemath

Rust, C11, C++20, and Python export the kernel families. The functions of `statistics` and the Cholesky factor are in Rust, C11, and C++20. Fortran 2008 binds the same names where a wrapper exists. Python adds PEP 561 typing. The same extension builds for Pyodide as a PyEmscripten wheel. The core library also builds for `wasm32-unknown-unknown`.

## Direct answers to common questions

Evaluating `rgsafemath` against Ozaki Scheme II or 1:64-FP64 AI GPUs? See or pick a question below.

## Seven-layer architecture

Every kernel is audited against 210–256-bit `mpmath` or MPFR. Reductions are also checked against an exact dyadic-rational oracle. Runtime and CI guards reject `-ffp-contract=fast` and `-ffast-math`.

v0.7.0 adds exact GEMM, ordered reductions, and runtime topology. It also adds an online Bayesian dispatcher and NVRTC runtime JIT. JAX CUDA XLA FFI and PyTorch enforce strict-device zero-host-copy. On RTX 5070 at N=8192, `goal_cert_crt_pcg` finishes in 161.4 ms (161.415 ms). Q16.112 s=14 takes 167.4 ms, 2.76x faster than cuSOLVER FP64 (461.3 ms). GEMMul8 s=14 fast takes 189.9 ms (189.884 ms) on the same problem. Single-pass `ReproAcc` beats Neal's xsum on all 5 Ryzen 9 9950X cases. It reaches 8.07x vs `xsum_large` and 10.81x vs `xsum_small`, bit-exact. Certified Cauchy-Schwarz s=12 cuts posterior-mean error by 49x-86x. Errors drop to 5.864e-13, 2.022e-13, and 7.371e-12 at N=1040, 2048, 4096. At N=8192, Q16.112 s=12 reaches 1.157e-12 posterior-mean error. Warm NVRTC quantize is 1.83x-1.89x faster, and the GPU bandit hits 3.49x. CUB `gpu_to_gpu` cancels to 0 (1e16 error) on adversarial cancellation. GPU `ReproAcc` stays at 0 ULP and order-invariant at N=1e5, 1e6, 1e7.

## Quickstart

## Documentation map

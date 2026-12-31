// MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// Kernels in the scf, arith, math and memref dialects of MLIR that call the C library.
//
// Build and run natively from the root of the repository, with the tools of LLVM 21:
//   cargo build --release -p rgsafemath-capi
//   mlir-opt --convert-scf-to-cf --convert-math-to-libm --convert-to-llvm \
//     --reconcile-unrealized-casts integrations/mlir/rgsafemath_kernels.mlir -o lowered.mlir
//   mlir-translate --mlir-to-llvmir lowered.mlir -o lowered.ll
//   llc -O3 -relocation-model=pic -filetype=obj lowered.ll -o kernels.o
//   cc -std=c11 -O2 -Iinclude integrations/mlir/test_mlir_rgsafemath.c kernels.o \
//     target/release/librgsafemath.a -lpthread -ldl -lm -o test_mlir
//   ./test_mlir
//
// For wasm32 lowering, pass --convert-cf-to-llvm --convert-math-to-llvm
// --finalize-memref-to-llvm='index-bitwidth=64'
// --convert-func-to-llvm='index-bitwidth=64' and llc -mtriple=wasm32-unknown-emscripten.

module {
  func.func private @rgsafemath_erfcx_certified(f64) -> f64
  func.func private @rgsafemath_lambert_w0_certified(f64) -> f64
  func.func private @rgsafemath_repro_sum(!llvm.ptr, i64) -> f64
  func.func private @rgsafemath_dot2(!llvm.ptr, !llvm.ptr, i64) -> f64
  func.func private @rgsafemath_log_sum_exp_certified(!llvm.ptr, i64) -> f64
  // MLIR 18 lowers math.exp and has no math.erfc. The naive product is still
  // exp(x*x) * erfc(x), with erfc as the libm call.
  func.func private @erfc(f64) -> f64

  func.func @mlir_naive_erfcx(%x: f64) -> f64 {
    %x2 = arith.mulf %x, %x : f64
    %e = math.exp %x2 : f64
    %c = func.call @erfc(%x) : (f64) -> f64
    %r = arith.mulf %e, %c : f64
    return %r : f64
  }

  func.func @mlir_certified_tunneling_rate(%x: f64, %z: f64) -> f64 {
    %ex = func.call @rgsafemath_erfcx_certified(%x) : (f64) -> f64
    %w0 = func.call @rgsafemath_lambert_w0_certified(%z) : (f64) -> f64
    %sum = arith.addf %ex, %w0 : f64
    return %sum : f64
  }

  func.func @mlir_naive_sum(%buf: memref<?xf64>, %n: index) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z0 = arith.constant 0.0 : f64
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z0) -> (f64) {
      %v = memref.load %buf[%i] : memref<?xf64>
      %next = arith.addf %acc, %v : f64
      scf.yield %next : f64
    }
    return %res : f64
  }

  func.func @mlir_certified_reduce_pack(%xptr: !llvm.ptr, %yptr: !llvm.ptr, %n: i64) -> f64 {
    %rs = func.call @rgsafemath_repro_sum(%xptr, %n) : (!llvm.ptr, i64) -> f64
    %dp = func.call @rgsafemath_dot2(%xptr, %yptr, %n) : (!llvm.ptr, !llvm.ptr, i64) -> f64
    %lse = func.call @rgsafemath_log_sum_exp_certified(%yptr, %n) : (!llvm.ptr, i64) -> f64
    %t = arith.addf %rs, %dp : f64
    %out = arith.addf %t, %lse : f64
    return %out : f64
  }
}

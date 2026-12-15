@0xd4a9e31f7c82b605;
# MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
#
# Canonical zero-copy Cap'n Proto wire schema for rgsafemath certified
# arithmetic, bit-exact rank-invariant ReproAcc superaccumulators, Ozaki-II
# certified matrix products, and federated SafeMathService RPC.
#
# Enables bit-exact accumulator merging, certified forward-error envelopes,
# and special-function evaluation across heterogeneous Rust, C++, Python, and
# Fortran services (e.g., rgpot / OmniPotentRPC).

enum PrecisionMode {
  accurate @0;
  certified @1;
  reproducible @2;
}

enum SpecialKernel {
  erfcx @0;
  erfc @1;
  erf @2;
  lambertW0 @3;
  lambertWm1 @4;
  phi1 @5;
  phi2 @6;
  sinpi @7;
  cospi @8;
  exp @9;
  expm1 @10;
  ln @11;
  ln1p @12;
  atan @13;
}

struct Sum2State {
  sum @0 :Float64;
  comp @1 :Float64;
}

struct Interval {
  lo @0 :Float64;
  hi @1 :Float64;
}

struct ErrorCertificate {
  value @0 :Float64;
  absBound @1 :Float64;
  ulpBound @2 :Float64;
  ieee754Bits @3 :UInt64;
  mode @4 :PrecisionMode;
}

# Exact 2144-bit signed radix-2^32 superaccumulator (67 Int64 limbs)
# matching `rgsafemath_repro_acc_t` for lossless RPC/IPC/mmap transport and
# associative cross-service merging.
struct ReproAccFrame {
  bins @0 :List(Int64);     # Always length 67 (RGSAFEMATH_REPRO_LIMBS)
  pending @1 :UInt32;
  flags @2 :UInt32;
  nanBits @3 :UInt64;
}

struct CertifiedMatrix {
  rows @0 :UInt64;
  cols @1 :UInt64;
  values @2 :List(Float64);    # Row-major rows * cols
  absBounds @3 :List(Float64); # Optional entrywise outward-rounded forward bounds
}

struct MatrixOperand {
  rows @0 :UInt64;
  cols @1 :UInt64;
  data @2 :List(Float64);
}

interface SafeMathService {
  # Verify remote worker is free of silent -ffp-contract=fast corruption.
  verifyNoFpContraction @0 () -> (ok :Bool, abiMajor :UInt32, abiMinor :UInt32, abiPatch :UInt32);

  # Accumulate a remote vector into a lossless ReproAcc wire frame.
  accumulateRepro @1 (values :List(Float64)) -> (frame :ReproAccFrame, finalized :ErrorCertificate);

  # Associatively merge an arbitrary list of ReproAcc wire frames from distributed workers.
  mergeReproFrames @2 (frames :List(ReproAccFrame)) -> (merged :ReproAccFrame, finalized :ErrorCertificate);

  # Certified Ozaki Scheme II CRT matrix multiplication.
  ozaki2Gemm @3 (a :MatrixOperand, b :MatrixOperand, certified :Bool) -> (result :CertifiedMatrix);

  # Batch evaluation of certified no_std elementary/special kernels (< 1 ULP).
  evalSpecialBatch @4 (kernel :SpecialKernel, inputs :List(Float64)) -> (outputs :List(Float64));
}

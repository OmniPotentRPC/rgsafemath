/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Zero-copy wire format of `schemas/rgsafemath.capnp`, and exact sums that merge from frames.
 *
 * Build and run from the root of the repository. The schema has an interface, so the program
 * needs the RPC libraries of Cap'n Proto also:
 *   cargo build --release -p rgsafemath-capi
 *   mkdir -p build/capnp && capnp compile -oc++:build/capnp --src-prefix=schemas schemas/rgsafemath.capnp
 *   g++ -std=c++20 -O2 -Iinclude -Ibuild/capnp integrations/capnp/test_capnp_rgsafemath.cpp \
 *     build/capnp/rgsafemath.capnp.c++ target/release/librgsafemath.a \
 *     -lcapnp-rpc -lcapnp -lkj-async -lkj -lpthread -ldl -lm -o build/capnp/test_capnp
 *   build/capnp/test_capnp
 */
#include "rgsafemath.h"
#include "rgsafemath.capnp.h"

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <kj/io.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static capnp::ReaderOptions one_frame_options(size_t words) {
    capnp::ReaderOptions options;
    // A getter counts its list again on every call. The matrix check reads
    // both lists twice, and a 14-word frame then needs 22 words. Eight extra
    // words cover that read and stay on the frame size.
    options.traversalLimitInWords = words == 0 ? 1 : words + 8;
    options.nestingLimit = 4;
    return options;
}

static uint64_t f64_bits(double x) {
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static void pack_repro_acc(const rgsafemath_repro_acc_t &acc, ReproAccFrame::Builder builder) {
    auto bins = builder.initBins(RGSAFEMATH_REPRO_LIMBS);
    for (int i = 0; i < RGSAFEMATH_REPRO_LIMBS; ++i) {
        bins.set(i, acc.bins[i]);
    }
    builder.setPending(acc.pending);
    builder.setFlags(acc.flags);
    builder.setNanBits(acc.nan_bits);
}

static rgsafemath_repro_acc_t unpack_repro_acc(ReproAccFrame::Reader reader) {
    rgsafemath_repro_acc_t acc = rgsafemath_repro_acc_init();
    auto bins = reader.getBins();
    for (int i = 0; i < RGSAFEMATH_REPRO_LIMBS && i < static_cast<int>(bins.size()); ++i) {
        acc.bins[i] = bins[i];
    }
    acc.pending = reader.getPending();
    acc.flags = reader.getFlags();
    acc.nan_bits = reader.getNanBits();
    return acc;
}

int main() {
    // 1. Federated 4-worker exact ReproAcc accumulation + Cap'n Proto wire transport
    std::vector<double> full = {
        1.0e16, 3.141592653589793, -1.0e15, 1.0e-12,
        -1.0e16, 2.718281828459045, 1.0e15, -0.5e-12,
        1.0e14, 0.125, -1.0e14, 0.0625,
        1.0e12, -1.0e12, 1.0e-9, -1.0e-9
    };
    const double ref_sum = rgsafemath_repro_sum(full.data(), full.size());

    // Simulate 4 heterogeneous remote workers serializing ReproAccFrame over Cap'n Proto
    std::vector<kj::Array<capnp::word>> wire_frames;
    wire_frames.reserve(4);
    for (size_t w = 0; w < 4; ++w) {
        rgsafemath_repro_acc_t local = rgsafemath_repro_acc_init();
        rgsafemath_repro_acc_add_slice(&local, full.data() + w * 4, 4);
        capnp::MallocMessageBuilder msg;
        auto frame = msg.initRoot<ReproAccFrame>();
        pack_repro_acc(local, frame);
        wire_frames.push_back(capnp::messageToFlatArray(msg));
    }

    // Merge frames in BOTH forward (0,1,2,3) and reversed (3,2,1,0) order from flat wire buffers!
    auto merge_order = [&](const int order[4]) {
        rgsafemath_repro_acc_t acc = rgsafemath_repro_acc_init();
        for (int idx = 0; idx < 4; ++idx) {
            capnp::FlatArrayMessageReader reader(
                wire_frames[order[idx]].asPtr(),
                one_frame_options(wire_frames[order[idx]].size()));
            auto frame = reader.getRoot<ReproAccFrame>();
            rgsafemath_repro_acc_t partial = unpack_repro_acc(frame);
            rgsafemath_repro_acc_merge(&acc, &partial);
        }
        return rgsafemath_repro_acc_finalize(&acc);
    };
    const int fwd[4] = {0, 1, 2, 3};
    const int rev[4] = {3, 2, 1, 0};
    double merged_fwd = merge_order(fwd);
    double merged_rev = merge_order(rev);

    // Benchmark 10,000 zero-copy ReproAccFrame serialize+deserialize+merge round-trips
    auto t0 = std::chrono::steady_clock::now();
    const int N_ITERS = 10000;
    volatile double sink = 0.0;
    for (int it = 0; it < N_ITERS; ++it) {
        capnp::FlatArrayMessageReader r0(
            wire_frames[0].asPtr(), one_frame_options(wire_frames[0].size()));
        capnp::FlatArrayMessageReader r1(
            wire_frames[1].asPtr(), one_frame_options(wire_frames[1].size()));
        rgsafemath_repro_acc_t a0 = unpack_repro_acc(r0.getRoot<ReproAccFrame>());
        rgsafemath_repro_acc_t a1 = unpack_repro_acc(r1.getRoot<ReproAccFrame>());
        rgsafemath_repro_acc_merge(&a0, &a1);
        sink = a0.bins[32];
    }
    (void)sink;
    double ns_per_merge =
        std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() /
        static_cast<double>(N_ITERS);

    // 2. Certified Ozaki Scheme II GEMM serialized as Cap'n Proto CertifiedMatrix
    double A[4] = {1.0e16, 1.0, 2.0, 3.0};
    double B[4] = {1.0, 0.0, -1.0e16, 1.0};
    double C[4] = {0}, Bnd[4] = {0};
    rgsafemath_ozaki2_gemm(A, B, 2, 2, 2, C, Bnd);

    capnp::MallocMessageBuilder mat_msg;
    auto cm = mat_msg.initRoot<CertifiedMatrix>();
    cm.setRows(2);
    cm.setCols(2);
    auto vals = cm.initValues(4);
    auto bnds = cm.initAbsBounds(4);
    for (int i = 0; i < 4; ++i) {
        vals.set(i, C[i]);
        bnds.set(i, Bnd[i]);
    }
    auto mat_wire = capnp::messageToFlatArray(mat_msg);
    capnp::FlatArrayMessageReader mat_reader(
        mat_wire.asPtr(), one_frame_options(mat_wire.size()));
    auto cm_in = mat_reader.getRoot<CertifiedMatrix>();
    bool mat_ok = (cm_in.getRows() == 2 && cm_in.getCols() == 2 &&
                   std::fabs(cm_in.getValues()[0] - 0.0) <= cm_in.getAbsBounds()[0] &&
                   std::fabs(cm_in.getValues()[1] - 1.0) <= cm_in.getAbsBounds()[1]);

    // 3. ErrorCertificate envelope round-trip
    capnp::MallocMessageBuilder cert_msg;
    auto ec = cert_msg.initRoot<ErrorCertificate>();
    ec.setValue(merged_fwd);
    ec.setAbsBound(0.0);
    ec.setUlpBound(0.5);
    ec.setIeee754Bits(f64_bits(merged_fwd));
    ec.setMode(PrecisionMode::REPRODUCIBLE);
    auto cert_wire = capnp::messageToFlatArray(cert_msg);
    capnp::FlatArrayMessageReader cert_reader(
        cert_wire.asPtr(), one_frame_options(cert_wire.size()));
    auto ec_in = cert_reader.getRoot<ErrorCertificate>();

    bool ok = (f64_bits(merged_fwd) == f64_bits(ref_sum)) &&
              (f64_bits(merged_rev) == f64_bits(ref_sum)) &&
              (ec_in.getIeee754Bits() == f64_bits(ref_sum)) &&
              (ec_in.getMode() == PrecisionMode::REPRODUCIBLE) &&
              mat_ok;

    std::printf(
        "{\"capnp_ok\": %s, \"frame_bytes\": %zu, \"ref_hex\": \"0x%016llx\", "
        "\"fwd_hex\": \"0x%016llx\", \"rev_hex\": \"0x%016llx\", "
        "\"decode_merge_ns\": %.1f, \"certified_matrix_ok\": %s}\n",
        ok ? "true" : "false",
        wire_frames[0].size() * sizeof(capnp::word),
        static_cast<unsigned long long>(f64_bits(ref_sum)),
        static_cast<unsigned long long>(f64_bits(merged_fwd)),
        static_cast<unsigned long long>(f64_bits(merged_rev)),
        ns_per_merge,
        mat_ok ? "true" : "false");

    return ok ? 0 : 1;
}

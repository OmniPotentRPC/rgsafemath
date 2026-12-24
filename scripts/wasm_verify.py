#!/usr/bin/env python3
"""Time rgsafemath kernels against NumPy and an exact reference.

The script prints one JSON object. Times are the minimum of five samples
after one warmup. The reference for a sum is math.fsum. The reference for
a dot or a norm is decimal at precision 80, rounded back to binary64.
ULP distance uses ordered IEEE bit ranks.
"""

from __future__ import annotations

import json
import math
import platform
import time
from decimal import Decimal, localcontext

import numpy as np

import rgsafemath as sm


def ulp_distance(got: float, want: float) -> int | None:
    if math.isnan(got) or math.isnan(want):
        return None
    if math.isinf(got) or math.isinf(want):
        return 0 if got == want else None

    def rank(value: float) -> int:
        bits = np.float64(value).view(np.uint64).item()
        if bits & 0x8000000000000000:
            return -int(bits & 0x7FFFFFFFFFFFFFFF)
        return int(bits)

    return abs(rank(got) - rank(want))


def minimum(fn, repeats: int = 5) -> tuple[float, object]:
    fn()
    best = None
    value = None
    for _ in range(repeats):
        start = time.perf_counter()
        value = fn()
        elapsed = time.perf_counter() - start
        if best is None or elapsed < best:
            best = elapsed
    return best, value


def hex_float(value) -> str:
    return float(np.asarray(value).reshape(-1)[0]).hex()


def decimal_dot(left: np.ndarray, right: np.ndarray) -> float:
    with localcontext() as ctx:
        ctx.prec = 80
        total = Decimal(0)
        for a, b in zip(left, right, strict=True):
            total += Decimal(float(a)) * Decimal(float(b))
        return float(total)


def row(
    name: str, n: int, rgs, numpy_value, reference: float, seconds: float, numpy_seconds: float
) -> dict:
    got = float(np.asarray(rgs).reshape(-1)[0])
    other = float(np.asarray(numpy_value).reshape(-1)[0])
    return {
        "kernel": name,
        "n": n,
        "seconds": seconds,
        "numpy_seconds": numpy_seconds,
        "rgs_hex": got.hex(),
        "numpy_hex": other.hex(),
        "reference_hex": float(reference).hex(),
        "rgs_ulps": ulp_distance(got, reference),
        "numpy_ulps": ulp_distance(other, reference),
    }


def main() -> dict:
    rng = np.random.default_rng(20261223)
    cancel = np.tile(np.array([1.0e16, 1.0, -1.0e16]), 100001)
    normal = rng.standard_normal(262_144)
    exp_x = np.linspace(-8.0, 8.0, 65_536)
    erfcx_x = np.linspace(-1.0, 4.0, 50_000)
    gemm_n = 48
    gemm_a = rng.standard_normal((gemm_n, gemm_n))
    gemm_b = rng.standard_normal((gemm_n, gemm_n))
    wide = np.zeros((24, 24))
    wide[:, 0::3] = 1.0e16
    wide[:, 1::3] = 1.0
    wide[:, 2::3] = -1.0e16
    rows = []

    seconds, got = minimum(lambda: sm.sum2(cancel))
    nseconds, ngot = minimum(lambda: np.sum(cancel))
    rows.append(
        row("sum2_cancellation", cancel.size, got, ngot, math.fsum(cancel), seconds, nseconds)
    )

    seconds, got = minimum(lambda: sm.sum2(normal))
    nseconds, ngot = minimum(lambda: np.sum(normal))
    rows.append(row("sum2_normal", normal.size, got, ngot, math.fsum(normal), seconds, nseconds))

    seconds, got = minimum(lambda: sm.dot2(normal, normal))
    nseconds, ngot = minimum(lambda: np.dot(normal, normal))
    rows.append(
        row("dot2_normal", normal.size, got, ngot, decimal_dot(normal, normal), seconds, nseconds)
    )

    ones = np.ones_like(cancel)
    seconds, got = minimum(lambda: sm.dot2(cancel, ones))
    nseconds, ngot = minimum(lambda: np.dot(cancel, ones))
    rows.append(
        row("dot2_cancellation", cancel.size, got, ngot, math.fsum(cancel), seconds, nseconds)
    )

    seconds, got = minimum(lambda: sm.repro_sum(cancel))
    nseconds, ngot = minimum(lambda: np.sum(cancel))
    rows.append(
        row("repro_sum_cancellation", cancel.size, got, ngot, math.fsum(cancel), seconds, nseconds)
    )

    seconds, got = minimum(lambda: sm.blue_norm2(normal[:65_536]))
    sample = normal[:65_536]
    nseconds, ngot = minimum(lambda: np.linalg.norm(sample))
    rows.append(
        row(
            "blue_norm2",
            sample.size,
            got,
            ngot,
            math.sqrt(decimal_dot(sample, sample)),
            seconds,
            nseconds,
        )
    )

    slice_seconds, got = minimum(lambda: sm.exp_certified_slice(exp_x))
    nseconds, ngot = minimum(lambda: np.exp(exp_x))
    with localcontext() as ctx:
        ctx.prec = 50
        ref = float(Decimal(1).exp())
    seconds, exp_one = minimum(lambda: sm.exp_certified_slice(np.array([1.0])))
    rows.append(row("exp_one", 1, exp_one[0], math.exp(1.0), ref, seconds, nseconds))
    rows[-1]["slice_n"] = int(exp_x.size)
    rows[-1]["slice_seconds"] = slice_seconds
    gaps = [ulp_distance(float(a), float(b)) for a, b in zip(got, ngot, strict=True)]
    rows[-1]["slice_numpy_max_ulps"] = max(gaps)
    rows[-1]["slice_matches_numpy"] = max(gaps) == 0

    seconds, got = minimum(lambda: sm.erfcx_certified_slice(erfcx_x))
    rows.append(
        {
            "kernel": "erfcx_certified_slice",
            "n": int(erfcx_x.size),
            "seconds": seconds,
            "rgs_hex": float(got[0]).hex(),
            "erfcx_30_hex": float(sm.erfcx_certified_slice(np.array([30.0]))[0]).hex(),
        }
    )

    seconds, got = minimum(lambda: sm.gemm_dot2(gemm_a, gemm_b))
    nseconds, ngot = minimum(lambda: gemm_a @ gemm_b)
    with localcontext() as ctx:
        ctx.prec = 80
        ref = Decimal(0)
        for k in range(gemm_n):
            ref += Decimal(float(gemm_a[0, k])) * Decimal(float(gemm_b[k, 0]))
        ref_f = float(ref)
    rows.append(row("gemm_dot2", gemm_n, got[0, 0], ngot[0, 0], ref_f, seconds, nseconds))

    ones = np.ones((24, 24))
    seconds, got = minimum(lambda: sm.exact_gemm(wide, ones))
    nseconds, ngot = minimum(lambda: wide @ ones)
    ozaki, _bound = sm.ozaki2_gemm(wide, ones, certified=False)
    rows.append(row("exact_gemm_cancellation", 24, got[0, 0], ngot[0, 0], 8.0, seconds, nseconds))
    rows.append(
        {
            "kernel": "ozaki2_gemm_cancellation",
            "n": 24,
            "rgs_hex": float(ozaki[0, 0]).hex(),
            "numpy_hex": float(ngot[0, 0]).hex(),
            "reference_hex": (8.0).hex(),
            "rgs_ulps": ulp_distance(float(ozaki[0, 0]), 8.0),
            "numpy_ulps": ulp_distance(float(ngot[0, 0]), 8.0),
            "note": (
                "Ozaki-II is not an exact product. "
                "A zero here is a lost cancellation, not a certified sum."
            ),
        }
    )

    topo = sm.hardware_topology()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "topology": {
            key: topo[key]
            for key in topo
            if key in ("source", "logical_cpus", "has_simd128", "has_avx512f", "has_avx2")
        },
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(main()))

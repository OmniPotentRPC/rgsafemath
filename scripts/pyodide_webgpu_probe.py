"""Call rgsafemath.webgpu from Pyodide and compare it with the native kernels."""

import time

import numpy as np

import rgsafemath as sm
from rgsafemath import webgpu as gpu

h = lambda v: np.float64(v).tobytes()[::-1].hex()
failed = 0
print("rgsafemath", sm.__version__, "device_available", gpu.device_available())


def check(name, fn, want):
    global failed
    start = time.perf_counter()
    try:
        got = [h(v) for v in np.atleast_1d(fn())]
        exp = [h(v) for v in np.atleast_1d(want)]
        ok = got == exp
        text = " ".join(got[:4])
    except Exception as exc:
        ok, text = False, f"{type(exc).__name__}: {exc}"[:300]
    failed += not ok
    print("ok  " if ok else "FAIL", name, text, f"{(time.perf_counter() - start) * 1e3:.1f} ms")


def check_dot2_long(n, allow_runtime):
    global failed
    want = sm.dot2(np.ones(n), np.ones(n))
    start = time.perf_counter()
    name = f"dot2 ones n={n}"
    try:
        got = gpu.dot2(np.ones(n), np.ones(n))
    except RuntimeError as exc:
        elapsed = (time.perf_counter() - start) * 1e3
        if allow_runtime:
            print("ok  ", name, f"RuntimeError: {exc}"[:300], f"{elapsed:.1f} ms")
            return
        failed += 1
        print("FAIL", name, f"RuntimeError: {exc}"[:300], f"{elapsed:.1f} ms")
        return
    except Exception as exc:
        failed += 1
        print(
            "FAIL",
            name,
            f"{type(exc).__name__}: {exc}"[:300],
            f"{(time.perf_counter() - start) * 1e3:.1f} ms",
        )
        return
    got_hex = h(got)
    known = {5316: "40b4c40000000000", 5318: "40b4c60000000000"}[n]
    ok = got_hex == h(want) and got_hex == known
    failed += not ok
    print("ok  " if ok else "FAIL", name, got_hex, f"{(time.perf_counter() - start) * 1e3:.1f} ms")


tile = np.array([1e16, 1.0, -1e16] * 8)
rng = np.random.default_rng(7)
ones = np.ones(4096)
check("sum2 tile", lambda: gpu.sum2(tile), sm.sum2(tile))
check("sum2 ones 4096", lambda: gpu.sum2(ones), sm.sum2(ones))
if h(sm.sum2(ones)) != "40b0000000000000":
    failed += 1
    print("FAIL", "sum2 ones 4096 native", h(sm.sum2(ones)))
for n in (1, 3, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 40, 63, 100, 257):
    v = rng.standard_normal(n) * 10.0 ** rng.integers(-12, 12, n)
    check(f"sum2 random n={n}", lambda v=v: gpu.sum2(v), sm.sum2(v))
    w = rng.standard_normal(n)
    check(f"dot2 random n={n}", lambda v=v, w=w: gpu.dot2(v, w), sm.dot2(v, w))
check("sum2 overflow", lambda: gpu.sum2(np.array([1e308] * 9)), sm.sum2(np.array([1e308] * 9)))
check("repro_sum tile", lambda: gpu.repro_sum(tile), sm.repro_sum(tile))
check(
    "dot2 cancel3",
    lambda: gpu.dot2([1e16, 1, -1e16], [1, 1, 1]),
    sm.dot2(np.array([1e16, 1, -1e16]), np.ones(3)),
)
check_dot2_long(5316, allow_runtime=False)
check_dot2_long(5318, allow_runtime=True)
xs = np.array([0.0, 1.0, -1.0, 3.0, 10.0, -5.5, 0.125, -20.0, 26.0, 1e-20])
check("erfcx slice", lambda: gpu.erfcx(xs), sm.erfcx_certified_slice(xs))
ys = sm.erfcx_certified_slice(xs)
check("erfcx_deriv slice", lambda: gpu.erfcx_deriv(xs, ys), sm.erfcx_deriv_slice(xs, ys))
try:
    got = gpu.repro_dot(np.array([1e16, 1.0, -1e16]), np.ones(3))
    print("note repro_dot returned", h(got))
except Exception as exc:
    print("note repro_dot raised", type(exc).__name__, str(exc)[:300])
try:
    big = gpu.dot2(np.ones(40000), np.ones(40000))
    print("note dot2 n=40000 returned", h(big), "native", h(sm.dot2(np.ones(40000), np.ones(40000))))
except Exception as exc:
    print("note dot2 n=40000 raised", type(exc).__name__, str(exc)[:200])
print("webgpu python failed", failed)

"""Call rgsafemath.webgpu from Pyodide and compare it with the native kernels."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

import rgsafemath as sm
from rgsafemath import webgpu as gpu
from rgsafemath import webgpu_repro as repro

try:
    from pyodide.ffi import JsException
except ImportError:  # Host runs of this file have no Pyodide.
    JsException = RuntimeError

_CAUGHT = (RuntimeError, ValueError, TypeError, OSError, MemoryError, OverflowError, JsException)


def _hex(value: object) -> str:
    return np.float64(value).tobytes()[::-1].hex()


failed = 0
print("rgsafemath", sm.__version__, "device_available", gpu.device_available())
if gpu.device_available():
    info = repro.require_device()
    print("require_device", ",".join(f"{key}={info[key]}" for key in sorted(info)))
    if repro.device_info() != info:
        failed += 1
        print("FAIL", "device_info differs from require_device")
    resident = repro.to_device(np.array([1.0e16, 1.0, -1.0e16]))


def check(name: str, fn: Callable[[], object], want: object) -> None:
    """Record one kernel. A raised error or a bit mismatch counts as a failure."""
    global failed
    start = time.perf_counter()
    try:
        got = [_hex(v) for v in np.atleast_1d(fn())]
        exp = [_hex(v) for v in np.atleast_1d(want)]
        ok = got == exp
        text = " ".join(got[:4])
    except _CAUGHT as exc:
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
    except _CAUGHT as exc:
        failed += 1
        print(
            "FAIL",
            name,
            f"{type(exc).__name__}: {exc}"[:300],
            f"{(time.perf_counter() - start) * 1e3:.1f} ms",
        )
        return
    got_hex = _hex(got)
    known = {5316: "40b4c40000000000", 5318: "40b4c60000000000"}[n]
    ok = got_hex == _hex(want) and got_hex == known
    failed += not ok
    print("ok  " if ok else "FAIL", name, got_hex, f"{(time.perf_counter() - start) * 1e3:.1f} ms")


tile = np.array([1e16, 1.0, -1e16] * 8)
rng = np.random.default_rng(7)
ones = np.ones(4096)
check("sum2 tile", lambda: gpu.sum2(tile), sm.sum2(tile))
check("sum2 ones 4096", lambda: gpu.sum2(ones), sm.sum2(ones))
if _hex(sm.sum2(ones)) != "40b0000000000000":
    failed += 1
    print("FAIL", "sum2 ones 4096 native", _hex(sm.sum2(ones)))
for n in (1, 3, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 40, 63, 100, 257):
    v = rng.standard_normal(n) * 10.0 ** rng.integers(-12, 12, n)
    check(f"sum2 random n={n}", lambda v=v: gpu.sum2(v), sm.sum2(v))
    w = rng.standard_normal(n)
    check(f"dot2 random n={n}", lambda v=v, w=w: gpu.dot2(v, w), sm.dot2(v, w))
check("sum2 overflow", lambda: gpu.sum2(np.array([1e308] * 9)), sm.sum2(np.array([1e308] * 9)))
for term in (np.inf, -np.inf, 1.7e308):
    for n in (2, 9, 40):
        v = np.linspace(1.0, 2.0, n)
        v[n // 2] = v[n // 2 - 1] = term
        check(f"sum2 not finite {term} n={n}", lambda v=v: gpu.sum2(v), sm.sum2(v))
        w = np.full(n, 2.0)
        check(f"dot2 not finite {term} n={n}", lambda v=v, w=w: gpu.dot2(v, w), sm.dot2(v, w))
        if not np.isinf(sm.sum2(v)) or not np.isinf(sm.dot2(v, w)):
            failed += 1
            print("FAIL", f"native not finite {term} n={n}", _hex(sm.sum2(v)), _hex(sm.dot2(v, w)))
top = np.finfo(np.float64).max
for large in (
    [top, top, -top],
    [-3.5594711432566133e307, top],
    [top, 1.0, top, 3.0, -top, -top, 0.5, 0.25, 7.0],
    [top] * 12 + [-top] * 12 + [1.0],
    [np.nan, top, top],
):
    v = np.array(large)
    check(f"sum2 large n={v.size}", lambda v=v: gpu.sum2(v), sm.sum2(v))
    w = np.full(v.size, 0.75)
    check(f"dot2 large n={v.size}", lambda v=v, w=w: gpu.dot2(v, w), sm.dot2(v, w))
    if not np.isnan(v).any() and not (np.isfinite(sm.sum2(v)) and np.isfinite(sm.dot2(v, w))):
        failed += 1
        print("FAIL", f"native large n={v.size}", _hex(sm.sum2(v)), _hex(sm.dot2(v, w)))
check(
    "dot2 past the window of repro_dot",
    lambda: gpu.dot2([1e200, 1.0], [1e200, 1.0]),
    sm.dot2(np.array([1e200, 1.0]), np.array([1e200, 1.0])),
)
check("repro_sum tile", lambda: gpu.repro_sum(tile), sm.repro_sum(tile))
check(
    "dot2 cancel3",
    lambda: gpu.dot2([1e16, 1, -1e16], [1, 1, 1]),
    sm.dot2(np.array([1e16, 1, -1e16]), np.ones(3)),
)
check_dot2_long(5316, allow_runtime=False)
check_dot2_long(5318, allow_runtime=False)
xs = np.array([0.0, 1.0, -1.0, 3.0, 10.0, -5.5, 0.125, -20.0, 26.0, 1e-20])
check("erfcx slice", lambda: gpu.erfcx(xs), sm.erfcx_certified_slice(xs))
ys = sm.erfcx_certified_slice(xs)
check("erfcx_deriv slice", lambda: gpu.erfcx_deriv(xs, ys), sm.erfcx_deriv_slice(xs, ys))
cancel_x = np.array([1e16, 1.0, -1e16])
cancel_y = np.ones(3)
native_dot = sm.repro_dot(cancel_x, cancel_y)
if _hex(native_dot) != _hex(np.float64(1.0)):
    failed += 1
    print("FAIL", "native repro_dot cancel3", _hex(native_dot))
check("webgpu.repro_dot cancel3", lambda: gpu.repro_dot(cancel_x, cancel_y), native_dot)
check(
    "webgpu_repro.repro_dot cancel3",
    lambda: repro.repro_dot(cancel_x, cancel_y),
    native_dot,
)
check("webgpu_repro.repro_sum tile", lambda: repro.repro_sum(tile), sm.repro_sum(tile))


def check_wide(name: str, fn: Callable[[], object]) -> None:
    """``flags & 32`` stays ``WideAccumulatorRequired``. A number is a failure."""
    global failed
    try:
        got = fn()
    except repro.WideAccumulatorRequired as exc:
        print("ok  ", name, type(exc).__name__)
        return
    except _CAUGHT as exc:
        failed += 1
        print("FAIL", name, f"{type(exc).__name__}: {exc}"[:300])
        return
    failed += 1
    print("FAIL", name, "returned", _hex(got))


check_wide("webgpu.repro_dot wide", lambda: gpu.repro_dot(np.array([1e200]), np.array([1e200])))
check_wide(
    "webgpu_repro.repro_dot wide",
    lambda: repro.repro_dot(np.array([1e200]), np.array([1e200])),
)
native_big = sm.dot2(np.ones(40000), np.ones(40000))
if _hex(native_big) != "40e3880000000000":
    failed += 1
    print("FAIL", "native dot2 n=40000", _hex(native_big))
check("dot2 ones n=40000", lambda: gpu.dot2(np.ones(40000), np.ones(40000)), native_big)
mixed = np.empty(40000, dtype=np.float64)
mixed[0::4] = 1.0e16
mixed[1::4] = 1.0
mixed[2::4] = -1.0e16
mixed[3::4] = 0.25
weights = np.empty(40000, dtype=np.float64)
weights[0::3] = 1.0
weights[1::3] = -2.0
weights[2::3] = 0.5
check(
    "dot2 mixed n=40000",
    lambda mixed=mixed, weights=weights: gpu.dot2(mixed, weights),
    sm.dot2(mixed, weights),
)
cancel = np.empty(40000, dtype=np.float64)
cancel[0::4] = 1.0e16
cancel[1::4] = 1.0
cancel[2::4] = -1.0e16
cancel[3::4] = 0.1
cancel_w = np.empty(40000, dtype=np.float64)
cancel_w[0::3] = 1.0
cancel_w[1::3] = -1.0
cancel_w[2::3] = 1.0e-16
check(
    "dot2 cancel n=40000",
    lambda cancel=cancel, cancel_w=cancel_w: gpu.dot2(cancel, cancel_w),
    sm.dot2(cancel, cancel_w),
)
long_rng = np.random.default_rng(7)
random_x = long_rng.standard_normal(40000)
random_y = long_rng.standard_normal(40000)
check(
    "dot2 random n=40000",
    lambda random_x=random_x, random_y=random_y: gpu.dot2(random_x, random_y),
    sm.dot2(random_x, random_y),
)
odd_x = long_rng.standard_normal(40007)
odd_y = long_rng.standard_normal(40007)
check(
    "dot2 random n=40007",
    lambda odd_x=odd_x, odd_y=odd_y: gpu.dot2(odd_x, odd_y),
    sm.dot2(odd_x, odd_y),
)
if gpu.device_available():
    check(
        "webgpu_repro GpuArray repro_sum",
        lambda: repro.repro_sum(resident),
        sm.repro_sum(np.array([1.0e16, 1.0, -1.0e16])),
    )


def check_not_silent_zero(name: str, fn: Callable[[], object], native: object) -> None:
    """Accept the native bits or a raised failure. A result of 0.0 fails."""
    global failed
    start = time.perf_counter()
    native_hex = _hex(native)
    try:
        got_hex = _hex(fn())
    except _CAUGHT as exc:
        elapsed = (time.perf_counter() - start) * 1e3
        print("ok  ", name, f"{type(exc).__name__}: {exc}"[:300], f"{elapsed:.1f} ms")
        return
    elapsed = (time.perf_counter() - start) * 1e3
    ok = got_hex == native_hex and got_hex != "0000000000000000"
    failed += not ok
    print("ok  " if ok else "FAIL", name, got_hex, f"{elapsed:.1f} ms")


over = np.ones(16_777_232)
check_not_silent_zero("sum2 ones n=16777232", lambda: gpu.sum2(over), sm.sum2(over))
long_ones = np.ones(1_456_000)
native_long = sm.dot2(long_ones, long_ones)
if _hex(native_long) != "4136378000000000":
    failed += 1
    print("FAIL", "native dot2 n=1456000", _hex(native_long))
check("dot2 ones n=1456000", lambda: gpu.dot2(long_ones, long_ones), native_long)
print("webgpu python failed", failed)

"""Parallel kernels in a forked child, whose thread pool has no threads.

`multiprocessing` forks by default on Linux up to Python 3.13.
"""

import os
import signal
import sys
import time
import warnings

import numpy as np
import pytest

import rgsafemath as sm

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux forks workers")

MATRIX = np.random.default_rng(7).standard_normal((300, 300))
LONG = np.linspace(0.01, 0.99, 200_000)
WORDS = np.array([sm.binary128_from_f64(x) for x in LONG[::10]], dtype=np.uint64)


def _parallel_long(name):
    function = getattr(sm, name)
    return lambda: function(LONG)


KERNELS = {
    **{
        name: _parallel_long(name)
        for name in sm.__all__
        if name.endswith("_parallel") and not name.startswith("atan2")
    },
    "atan2_certified_slice_parallel": lambda: sm.atan2_certified_slice_parallel(LONG, LONG[::-1]),
    "binary128_add": lambda: sm.binary128_add(WORDS, WORDS, threads=4),
    "binary128_sum": lambda: sm.binary128_sum(WORDS, threads=4),
    "binary128_dot": lambda: sm.binary128_dot(WORDS, WORDS, threads=4),
    "blue_norm2_rows of short rows": lambda: sm.blue_norm2_rows(LONG[:199_998].reshape(-1, 3)),
    "exact_gemm": lambda: sm.exact_gemm(MATRIX, MATRIX),
    "gemm_dot2": lambda: sm.gemm_dot2(MATRIX, MATRIX),
    "ozaki2_gemm": lambda: sm.ozaki2_gemm(MATRIX, MATRIX)[0],
    "blue_norm2_rows": lambda: sm.blue_norm2_rows(MATRIX),
}


@pytest.mark.parametrize("name", KERNELS)
def test_a_forked_child_computes_the_same_bits(name):
    kernel = KERNELS[name]
    expected = kernel()  # Starts the threads of this process.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if child == 0:
        code = 2
        try:
            code = 0 if np.array_equal(kernel(), expected) else 1
        finally:
            os._exit(code)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        ended, status = os.waitpid(child, os.WNOHANG)
        if ended:
            assert os.waitstatus_to_exitcode(status) == 0
            return
        time.sleep(0.005)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    pytest.fail(f"{name} does not return in a forked child")

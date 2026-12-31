# MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

"""Several Python threads, with the interpreter lock and on a build without it."""

import subprocess
import sys
import sysconfig
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import rgsafemath as sm

THREADS = 8


def at_once(work):
    """Runs `work(0)` to `work(THREADS - 1)` in threads that start together."""
    start = threading.Barrier(THREADS)

    def run(number):
        start.wait()
        return work(number)

    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(run, range(THREADS)))


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="this interpreter needs its lock"
)
def test_the_import_does_not_enable_the_lock():
    code = "import sys, rgsafemath; assert not sys._is_gil_enabled()"
    subprocess.run([sys.executable, "-W", "error", "-c", code], check=True)


def test_threads_can_read_the_same_arrays():
    rng = np.random.default_rng(1)
    x, matrix = rng.standard_normal(40_000), rng.standard_normal((60, 60))
    for call in (
        lambda: sm.sum2(x),
        lambda: sm.repro_dot(x, x[::-1]),
        lambda: sm.exp_certified_slice(x).tobytes(),
        lambda: sm.erf_certified_slice_parallel(x).tobytes(),
        lambda: sm.gemm_dot2(matrix, matrix).tobytes(),
        lambda: sm.exact_gemm(matrix, matrix).tobytes(),
        lambda: sm.blue_norm2_rows(matrix).tobytes(),
    ):
        expected = call()
        for results in at_once(lambda _, fn=call: [fn() for _ in range(5)]):
            assert results == [expected] * 5


def test_threads_can_fill_one_ordered_sum():
    n = THREADS * 2000
    values = np.random.default_rng(2).standard_normal(n)
    expected = sm.OrderedF64(1, n)
    expected.push_span_bits(0, values.view(np.uint64))
    shared = sm.OrderedF64(1, n)

    def push(number):
        for index in range(number, n, THREADS):
            shared.push(index, values[index])
            shared.block_count()

    at_once(push)
    assert shared.finish_bits() == expected.finish_bits()


def test_threads_can_merge_two_ordered_sums_into_each_other():
    for _ in range(50):
        parts = sm.OrderedF64(1, 2), sm.OrderedF64(1, 2)
        parts[0].push(0, 1.0)
        parts[1].push(1, 2.0)

        def merge(number, pair=parts):
            try:
                pair[number % 2].merge(pair[1 - number % 2])
            except ValueError as error:
                assert "overlap" in str(error)

        at_once(merge)
        finished = []
        for part in parts:
            try:
                finished.append(part.finish())
            except ValueError as error:
                assert "missing" in str(error)
        assert finished in ([3.0], [3.0, 3.0])


@pytest.mark.parametrize(
    ("prepare", "call"),
    [
        (lambda x: (x,), lambda y: sm.dot_k(y, y, k=40)),
        (lambda x: (np.tile(x, 25),), sm.exact_sum),
        (
            lambda x: (
                np.tile(x, 2).reshape(800, 1000),
                np.tile(x, 2).reshape(1000, 800),
            ),
            sm.ozaki2_gemm,
        ),
        (
            lambda x: (np.ones((20 * x.size, 2), np.uint64),),
            lambda y: sm.binary128_sum(y, accumulate=2),
        ),
    ],
)
def test_a_long_computation_lets_other_threads_run(prepare, call):
    x = np.random.default_rng(3).standard_normal(400_000)
    args = prepare(x)
    done = threading.Event()

    def compute():
        call(*args)
        done.set()

    thread = threading.Thread(target=compute)
    thread.start()
    turns = 0
    while not done.is_set():
        time.sleep(0.0005)
        turns += 1
    thread.join()
    # With the lock held for the whole computation there are one or two.
    assert turns > 4

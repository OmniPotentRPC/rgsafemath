===========================
Getting started with Python
===========================


Install the PyO3 + NumPy wheel (Python 3.10+ abi3):

.. code:: bash

    pip install rgsafemath

Or build locally with ``maturin``:

.. code:: bash

    maturin develop --release
    pytest tests/python/

Compensated reductions and Ozaki-II
-----------------------------------

.. code:: python

    import numpy as np
    import rgsafemath as sm

    assert sm.verify_no_fp_contraction() is True

    x = np.array([1e16, 1.0, -1e16, 2.0], dtype=np.float64)
    y = np.array([1.0, 3.0, 1.0, 2.0], dtype=np.float64)

    assert sm.sum2(x) == 3.0
    assert sm.repro_sum(x) == 3.0
    assert sm.dot2(x, y) == 7.0
    assert sm.exact_dot(x, y) == 7.0

    val, bound = sm.ozaki2_dot(x, y, certified=True)
    assert abs(val - 7.0) <= bound

    a = np.array([[1e16, 1.0], [2.0, 3.0]], dtype=np.float64)
    b = np.array([[1.0, 0.0], [-1e16, 1.0]], dtype=np.float64)
    c, cb = sm.ozaki2_gemm(a, b, certified=True)
    assert abs(c[0, 0]) <= cb[0, 0]

Batched SIMD slices
-------------------

``erfcx_certified_slice`` and ``sincospi_certified_slice`` evaluate the certified
kernels on a whole ``float64`` buffer.
``erfcx(0)`` is 1, and ``sinpi(0.5)`` / ``cospi(0.5)`` are 1 and 0.

.. code:: python

    import numpy as np
    import rgsafemath as sm

    xs = np.array([0.0, 0.5], dtype=np.float64)
    erfcx = sm.erfcx_certified_slice(xs)
    s, c = sm.sincospi_certified_slice(xs)
    assert abs(float(erfcx[0]) - 1.0) < 1e-12
    assert abs(float(s[1]) - 1.0) < 1e-12
    assert abs(float(c[1]) - 0.0) < 1e-12

Kahan and SIAM primitives
-------------------------

``solve_quadratic_real`` returns the ordered real roots ``(r_min, r_max)`` of
``a x^2 + b x + c`` (or ``None`` when no real root exists).
``angle_rad`` is the Euclidean angle in radians.
``welford_stats`` returns cancellation-free ``(count, mean, m2, variance_pop, variance_sample)``
(``m2`` is the sum of squared deviations).
``ruiz_equilibrate`` returns ``(equilibrated, dr, dc, iters)`` for a 2D row-major
matrix without mutating the input.
``mgs2_reorthogonalize`` runs two-pass modified Gram-Schmidt on a 2D row-major ``(m, k)`` basis and returns ``(q_orth, rank)``.

.. code:: python

    import numpy as np
    import rgsafemath as sm

    lo, hi = sm.solve_quadratic_real(1.0, -3.0, 2.0)
    assert abs(lo - 1.0) < 1e-12 and abs(hi - 2.0) < 1e-12

    u = np.array([1.0, 0.0])
    v = np.array([0.0, 1.0])
    theta = sm.angle_rad(u, v)
    assert abs(theta - np.pi / 2) < 1e-12

    samples = np.array([1e9, 1e9 + 1.0, 1e9 + 2.0])
    count, mean, m2, var_pop, var_sample = sm.welford_stats(samples)
    assert count == 3 and abs(mean - (1e9 + 1.0)) < 1e-6

    mat = np.array([[2.0, 0.0], [0.0, 4.0]], dtype=np.float64)
    eq, dr, dc, iters = sm.ruiz_equilibrate(mat, max_iters=5, tol=1e-8)
    assert eq.shape == (2, 2) and len(dr) == 2 and len(dc) == 2 and iters >= 1

    q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    q_orth, rank = sm.mgs2_reorthogonalize(q)
    assert q_orth.shape == (2, 2) and rank == 2

Zero-copy DLPack
----------------

``dlpack_sum2``, ``dlpack_repro_sum``, and ``dlpack_dot2`` accept a CPU DLPack tensor
(``float64``, ``float32``, ``float16``, ``bfloat16``) from NumPy, PyTorch, or JAX.

.. code:: python

    import numpy as np
    import rgsafemath as sm

    x = np.array([1e16, 1.0, -1e16, 2.0], dtype=np.float64)
    y = np.array([1.0, 3.0, 1.0, 2.0], dtype=np.float64)
    assert sm.dlpack_sum2(x) == 3.0
    assert sm.dlpack_repro_sum(x) == 3.0
    assert sm.dlpack_dot2(x, y) == 7.0

GIL release
-----------

Numeric entry points drop the GIL for the Rust call, so a thread pool can run
disjoint arrays without serializing on the interpreter.

.. code:: python

    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import rgsafemath as sm

    x = np.array([1e16, 1.0, -1e16, 2.0], dtype=np.float64)
    chunks = [x.copy() for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        totals = list(pool.map(sm.sum2, chunks))
    assert totals == [3.0, 3.0, 3.0, 3.0]

Exact GEMM dispatch
-------------------

``exact_gemm(a, b, backend``"auto")= rounds ``A @ B`` once.
``auto`` asks the process-wide bandit.
Other backends are ``bounded_limbs``, ``sparse_panel``, ``output_lattice_crt``, and
``output_lattice_sparse_low_byte``.
``hardware_topology()`` reports ``source`` (``hwloc``, ``sysfs``, or ``compile_time``) and
cache sizes in bytes.
``dispatcher_set_policy(policy, beta=0.25)`` accepts ``analytical`` (also
``analytical_only``), ``bayesian_lcb`` (also ``lcb``), or ``thompson``.
``dispatcher_reset()`` restores the cold-start prior and keeps the current policy.
``dispatcher_stats()`` returns ``policy``, ``beta``, ``seed``, and per-arm counters.

PEP 561 static typing
---------------------

The wheel ships
``rgsafemath/py.typed`` and ``rgsafemath/__init__.pyi``. mypy and pyright resolve ``sum2``, ``erfcx_certified_slice``, and ``solve_quadratic_real``
from that stub without a local overlay.

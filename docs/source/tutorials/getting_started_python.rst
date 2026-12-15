===========================
Getting started with Python
===========================


.. contents::

Install the PyO3 + NumPy wheel (Python 3.10+ abi3):

.. code:: bash

    pip install rgsafemath

Or build locally with ``maturin``:

.. code:: bash

    maturin develop --release
    pytest tests/python/test_rgsafemath.py

1 Usage with NumPy
------------------

.. code:: python

    import numpy as np
    import rgsafemath as sm

    assert sm.verify_no_fp_contraction()

    x = np.array([1e16, 1.0, -1e16, 2.0], dtype=np.float64)
    y = np.array([1.0, 3.0, 1.0, 2.0], dtype=np.float64)

    assert sm.sum2(x) == 3.0
    assert sm.dot2(x, y) == 7.0
    assert sm.exact_dot(x, y) == 7.0

    val, bound = sm.ozaki2_dot(x, y, certified=True)
    assert abs(val - 7.0) <= bound

    a = np.array([[1e16, 1.0], [2.0, 3.0]], dtype=np.float64)
    b = np.array([[1.0, 0.0], [-1e16, 1.0]], dtype=np.float64)
    c, cb = sm.ozaki2_gemm(a, b, certified=True)
    assert abs(c[0, 0]) <= cb[0, 0]

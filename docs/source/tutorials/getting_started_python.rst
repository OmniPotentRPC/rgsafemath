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

One length per atom
-------------------

An array of forces has one row per atom and three components per row.
With ``blue_norm2_rows`` each row gets its own scale.
A large force on one atom cannot erase a small force on another.
The result keeps every axis except the last, so a stack of images gives one
length per atom in each image.

.. code:: python

    import numpy as np
    from rgsafemath import blue_norm2, blue_norm2_rows

    forces = np.array([[3e200, 4e200, 0.0], [3e-200, 0.0, 4e-200]])
    lengths = blue_norm2_rows(forces)
    np.testing.assert_allclose(lengths, [5e200, 5e-200], rtol=3e-16)
    assert np.argmax(lengths) == 0

    path = np.stack([forces, forces / 2])
    assert blue_norm2_rows(path).shape == (2, 2)
    assert blue_norm2_rows(forces[:, ::-1])[1] == blue_norm2(forces[1, ::-1])

The lengths are ``5e200`` and ``5e-200``.
Squaring the components directly would overflow in one row and underflow in the
other.
Use ``blue_norm2`` for a single length over the entire array.
An empty component axis gives zero for each row.

Batched SIMD slices
-------------------

``erfcx_certified_slice`` evaluates ``erfcx`` over a ``float64`` buffer.
``sincospi_certified_slice`` evaluates ``sinpi`` and ``cospi`` together.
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

``solve_quadratic_real`` returns ordered real roots ``(r_min, r_max)`` or ``None``.
``angle_rad`` computes the Euclidean angle in radians.
``welford_stats`` returns ``(count, mean, m2, variance_pop, variance_sample)``.
Here ``m2`` is the sum of squared deviations without cancellation.
``ruiz_equilibrate`` returns ``(equilibrated, dr, dc, iters)`` for a 2D array.
It does not mutate the input matrix.
``mgs2_reorthogonalize`` runs two-pass modified Gram-Schmidt on an ``(m, k)`` basis.
It returns ``(q_orth, rank)``.
A NaN or an infinity in the input of these two gives NaN in the output.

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

Numeric entry points drop the GIL for the Rust call.
A thread pool can run disjoint arrays in parallel without serializing.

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
Other backends are ``bounded_limbs``, ``sparse_panel``, and ``output_lattice_crt``.
``output_lattice_sparse_low_byte`` enables the sparse mod-256 low-byte channel.
``hardware_topology()`` returns ``source`` (``hwloc``, ``sysfs``, or ``compile_time``).
Its cache sizes are reported in bytes.
``dispatcher_set_policy(policy, beta=0.25)`` sets the online dispatch policy.
Valid policies are ``analytical``, ``bayesian_lcb``, and ``thompson``.
Aliases ``analytical_only`` and ``lcb`` are also accepted.
``dispatcher_reset()`` restores the cold-start prior and keeps the policy.
``dispatcher_stats()`` returns ``policy``, ``beta``, ``seed``, and per-arm counters.

Correctly rounded residual
--------------------------

``gemm_exact_residual(a, b, c)`` returns ``C - A @ B`` with one rounding.
Inputs are converted to ``float64``.
Nonfinite values are rejected.

.. code:: python

    import numpy as np
    import rgsafemath as sm

    a = np.array([[1.0e16, 1.0], [2.0, 3.0]], dtype=np.float64)
    eye = np.eye(2)
    residual = sm.gemm_exact_residual(eye, a, a)
    assert residual.shape == (2, 2)
    assert np.all(residual == 0.0)

    product = sm.exact_gemm(a, np.array([[1.0, 0.0], [-1.0e16, 1.0]]), backend="auto")
    limbs = sm.exact_gemm(a, np.array([[1.0, 0.0], [-1.0e16, 1.0]]), backend="bounded_limbs")
    assert np.array_equal(product, limbs)
    assert product[0, 0] == 0.0 and product[0, 1] == 1.0 and product[1, 1] == 3.0

OrderedF64
----------

``OrderedF64(stream, length, operation``"sum")= keeps logical positions.
``operation`` is ``sum``, ``product``, or ``difference``.
``to_wire`` / ``from_wire`` use the ``RGO1`` layout.
Push order does not change ``finish``.

.. code:: python

    import rgsafemath as sm

    left = sm.OrderedF64(7, 2, "sum")
    right = sm.OrderedF64(7, 2, "sum")
    left.push(0, 1.0)
    right.push(1, 2.0)
    left.merge(right)
    assert left.finish() == 3.0
    wire = left.to_wire()
    assert wire[:4] == b"RGO1"
    restored = sm.OrderedF64.from_wire(wire)
    assert restored.finish() == 3.0

Goal-certified posterior bounds
-------------------------------

``goal_cert_gp_posterior`` returns a 5-tuple of arrays.
The fields are ``(mean_center, mean_half_width, var_lo, var_hi, var_width)``.
``b_mat`` and ``x_mat`` have shape ``(n, m_rhs)`` with ``m_rhs >`` 2=.
``k_star_diag`` has one entry per query column.
``goal_cert_pcg_refine`` returns those five arrays plus refinement metadata.
The trailing tuple is ``(rounds_used, column_updates, converged)``.
``l_mat`` is a coarse lower-triangular factor with positive diagonal pivots.

.. code:: python

    import numpy as np
    import rgsafemath as sm

    k = np.array([[4.0, 0.0], [0.0, 4.0]])
    b = np.array([[4.0, 0.0], [0.0, 4.0]])
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    noise = np.array([1.0, 1.0])
    k_star = np.array([4.0])
    center, half, var_lo, var_hi, width = sm.goal_cert_gp_posterior(
        k, b, x, noise, k_star
    )
    assert center.shape == (1,)
    assert float(half[0]) == 0.0
    assert float(width[0]) == 0.0

    ell = np.array([[2.0, 0.0], [0.0, 2.0]])
    (
        center,
        half,
        var_lo,
        var_hi,
        width,
        rounds,
        updates,
        converged,
    ) = sm.goal_cert_pcg_refine(k, noise, ell, b, k_star, 1.0e-8, 1.0e-12, 4)
    assert converged is True
    assert float(half[0]) == 0.0
    assert rounds >= 0 and updates >= 0

Topology and the dispatcher
---------------------------

.. code:: python

    import rgsafemath as sm

    topo = sm.hardware_topology()
    assert topo["source"] in ("hwloc", "sysfs", "compile_time")
    assert topo["logical_cpus"] >= 1
    assert topo["l2_bytes"] >= 0

    sm.dispatcher_set_policy("bayesian_lcb", beta=0.25)
    stats = sm.dispatcher_stats()
    assert stats["policy"] == "bayesian_lcb"
    assert stats["beta"] == 0.25
    assert set(stats["arms"]) == {
        "bounded_limb",
        "sparse_panel",
        "output_lattice_crt",
        "output_lattice_low_byte",
    }
    sm.dispatcher_reset()

PEP 561 static typing
---------------------

The wheel ships ``rgsafemath/py.typed`` and ``rgsafemath/__init__.pyi``.
Type checkers like mypy and pyright resolve all exported kernels from that stub.

Pyodide
-------

The Python extension is a supported ``wasm32-unknown-emscripten`` target.
``scripts/build_pyodide_wheel.sh`` also builds the core for
``wasm32-unknown-unknown``.
That core is built with ``std`` and without it.
It writes a PEP 783 wheel for Pyodide 314.
The platform tag is ``cp314-cp314-pyemscripten_2026_0_wasm32``.
That tag already names CPython 3.14.
An abi3 wheel would not load on any other Pyodide.
Micropip installs the wheel in the browser or in Node.
The build uses Rust 1.93 or newer and the Pyodide cross environment.
The driver is CPython 3.14 already present in the environment.
``bash scripts/fresh_wasm.sh`` loads that wheel in Pyodide 314 and compares the
kernels with a native build.

The Pyodide wheel is built without ``par``.
Pyodide will not load a pthread side module.
``scripts/build_browser_threads.sh`` links a separate main module with pthreads.
The Pyodide wheel stays single-threaded.
``par`` itself builds for both wasm targets.
Rayon stays on native hosts.
An Emscripten build with atomics runs those loops on ``std::thread`` when a second
thread starts.
Every other wasm build runs the same loops in order.
``wasm32-unknown-unknown`` cannot spawn a thread.
``Instant::now`` is not called on ``wasm32-unknown-unknown``.
The product bits do not depend on that clock.
simd128 is enabled for the wheel.
The explicit simd128 bodies that beat the scalar wasm loops are ``sum2``, ``dot2``,
``blue_norm2``, the elementary slices, and ``gemv_dot2``.
Each lane's product error is the correctly rounded software FMA.
Relaxed madd is not used.
The kernels match the native build on the public numeric entries.
Ozaki-II stays the scalar certified approximation.
It is not ``exact_gemm``.
A cancellation product whose exact entry is 8 can come back as 0.

``torch_ops``, ``torch_autograd``, and ``jax_ops`` import on Pyodide.
Pyodide 314 has no Torch wheel and no JAX wheel.
Those operators evaluate the rgsafemath kernels on the arrays already in the
page.
On emscripten, ``webgpu.repro_sum``, ``webgpu.sum2``, and ``webgpu.repro_dot`` submit
the shader through navigator.gpu.
The host path runs the Dawn WGSL module when a Vulkan adapter exists.
``webgpu.repro_dot`` is the in-range product on that same device.
``scripts/webgpu_chrome.mjs`` runs the same shaders in headless Chrome.
On SwiftShader, ``repro_sum`` and ``sum2`` of the length-24 cancellation tile both
return 8.
``repro_sum`` of the length-4000 tile returns 1500.
``repro_dot`` of [1e16, 1, -1e16] with [1, 1, 1] returns 1.
A product that needs the wide accumulator returns flags, not a host number.
``sum2`` of fewer than eight values is one sequential chain.
Eight or more values use four workgroups of four native lanes.
Fill, merge, and the scalar tail are separate entry points, so each soft-float
operation stays one call site.
The host dispatches four workgroups for the fill, one for the merge, and one for
the tail.
The bits match the native lane sum.
WGSL has no ``f64``.
The shaders emulate the reduction with integer limbs.
``webgpu.erfcx`` and ``webgpu.erfcx_deriv`` run ``webgpu_f64.wgsl`` in one workgroup.
``webgpu.dot2`` runs those integer add, multiply, divide, and fused multiply-add
operations as sixteen workgroups.
Each workgroup is one lane, and a second dispatch merges those lanes.
The lane kernel calls each operation from one site.
The interpreter for ``erfcx`` stays a sequential loop with one site per operation.
The lane counts match the native product.
One lane is used below 8, and eight lanes from 8 to 15.
Sixteen lanes run from 16 up.
One 8-lane residual follows when at least eight elements remain.
The scalar tail is last.
``erfcx`` and ``erfcx_deriv`` follow the certified scalar steps.
Headless Chrome on SwiftShader returns the native bits, including ``dot2`` of
[1e16, 1, -1e16] with [1, 1, 1], which is 1, and ``erfcx(1)``.
Where ``webgpu.sum2`` or ``webgpu.dot2`` is not finite, the device also takes the
exact sum, because a running sum can overflow on the way to a finite one.
``webgpu.dot2`` stays infinite or NaN where a product needs the wide accumulator.
An empty ``dot2`` is +0 and is not dispatched.
A missing adapter raises ``RuntimeError`` and does not substitute a host result.

CUDA and HIP are not in the WebAssembly build.
``register_cuda_ops`` and a CUDA ``register_xla_ffi`` raise ``RuntimeError`` before
any library search.
A stable library that reports CUDA is refused the same way.
The call does not copy device buffers to the host and does not invent a result.

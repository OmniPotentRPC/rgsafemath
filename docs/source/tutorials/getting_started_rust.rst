=========================
Getting started with Rust
=========================


.. contents::

Add ``rgsafemath-core`` to your ``Cargo.toml``:

.. code:: toml

    [dependencies]
    rgsafemath-core = "0.1"

For ``no_std + alloc`` targets, disable default features:

.. code:: toml

    [dependencies]
    rgsafemath-core = { version = "0.1", default-features = false }

Optional Cargo features:

- ``std`` (default): runtime CPU feature detection (AVX-512F / AVX2+FMA) and hardware ``mul_add``.

- ``par``: Rayon-parallel row dispatch in ``gemm_dot2`` and ``ozaki2_gemm``.

- ``ndarray``: typed ``ndarray::ArrayView1`` / ``ArrayView2`` adapters.

- ``serde``: serialization for ``OzakiMode``, ``OzakiGemm``, ``Interval``, and ``ErrorClass``.

1 Basic usage
-------------

.. code:: rust

    use rgsafemath_core::{
        dot2, ozaki2_gemm, sum2, sum_k, verify_no_fp_contraction, OzakiMode,
    };

    assert!(verify_no_fp_contraction());

    let xs = [1.0e16, 1.0, -1.0e16, 2.0];
    let ys = [1.0, 3.0, 1.0, 2.0];
    assert_eq!(sum2(&xs), 3.0);
    assert_eq!(dot2(&xs, &ys), 7.0);

    // Survives condition numbers beyond 10^35 using K=4 fold compensation.
    let extreme = [1.0e35, 1.0e18, 1.0, -1.0e35, -1.0e18];
    assert_eq!(sum_k(&extreme, 4), 1.0);

    // Entrywise certified Ozaki Scheme II GEMM.
    let a = [1.0e16, 1.0, 2.0, 3.0];
    let b = [1.0, 0.0, -1.0e16, 1.0];
    let res = ozaki2_gemm(&a, &b, 2, 2, 2, OzakiMode::Certified);
    let bounds = res.abs_bound.as_ref().unwrap();
    assert!(res.value[0].abs() <= bounds[0]);

===========================
Usage & Adoption Statistics
===========================


Public, aggregate adoption and distribution metrics for ``rgsafemath`` are
refreshed automatically each week from public registry and scholarly APIs.
Machine-readable snapshot (including longitudinal history): `stats.json <https://rgsafemath.rgoswami.me/_static/stats.json>`_.

.. note::

   **Privacy guarantee**: ``rgsafemath``, ``rgsafemath-core``, and ``rgsafemath-capi`` contain **zero** runtime telemetry and never phone home. All figures below come exclusively from public package registries (crates.io, PyPI), GitHub, and cookieless Antics documentation aggregates.

.. list-table:: Adoption Summary
   :header-rows: 1
   :widths: auto

   * - Metric
     - Value
     - Scope
   * - **Total Downloads**
     - **891**
     - crates.io + PyPI + GitHub
   * - **GitHub Community**
     - **2 stars | 0 forks**
     - 9 releases (v0.6.0)
   * - **Scholarly Citations**
     - **0**
     - 0 tracked DOI(s)
   * - **Docs Traffic (30d)**
     - **22 views**
     - 17 visitor-days (Antics)

.. figure:: /_static/adoption_summary.svg
   :alt: Bar chart of rgsafemath cumulative downloads by distribution channel
   :align: center
   :width: 100%

   Cumulative tracked downloads as of 2026-12-18 UTC (updated weekly via GitHub Actions).

Package Registries & Releases
-----------------------------

.. table::

    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+-----------------------+
    | Channel                                                                   | Package / Artifact              | Latest     | Total Downloads | Recent / Notes        |
    +===========================================================================+=================================+============+=================+=======================+
    | `crates.io <https://crates.io/crates/rgsafemath-core>`_                   | ``rgsafemath-core``             | ``0.6.0``  |             562 | 562 (90d), 3 versions |
    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+-----------------------+
    | `crates.io <https://crates.io/crates/rgsafemath-capi>`_                   | ``rgsafemath-capi``             | ``0.6.0``  |               8 | 8 (90d), 3 versions   |
    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+-----------------------+
    | `PyPI <https://pypi.org/project/rgsafemath/>`_                            | ``rgsafemath``                  | ``0.6.0``  |             298 | 298 (30d), 2 releases |
    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+-----------------------+
    | `GitHub Releases <https://github.com/OmniPotentRPC/rgsafemath/releases>`_ | ``Release assets & installers`` | ``v0.6.0`` |              23 | 9 tagged releases     |
    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+-----------------------+

Documentation Traffic
---------------------

Documentation pages on ``rgsafemath.rgoswami.me`` use cookieless,
privacy-respecting `Antics <https://antics.turtletech.us/>`_ analytics.
View the live read-only public dashboard: `Antics public dashboard <https://antics.turtletech.us/share/5cfd7f90-5d0f-4d97-a4f4-2c9640dfd9f2>`_.

.. table::

    +-----------------------+-------+
    | Metric (30d snapshot) | Count |
    +=======================+=======+
    | Visitor-days          |    17 |
    +-----------------------+-------+
    | Pageviews             |    22 |
    +-----------------------+-------+

.. table::

    +-------------------------+--------------+-----------+
    | Top Documentation Pages | Visitor-days | Pageviews |
    +=========================+==============+===========+
    | ``/``                   |           12 |        16 |
    +-------------------------+--------------+-----------+
    | ``Crawler``             |            3 |         5 |
    +-------------------------+--------------+-----------+
    | ``/genindex.html``      |            1 |         1 |
    +-------------------------+--------------+-----------+

Updating These Statistics
-------------------------

This page and
``docs/source/_static/stats.json`` are regenerated automatically each week by ``.github/workflows/update_stats.yml``
using ``TurtleTech-ehf/meerkat``.
Last updated: **2026-12-18T06:43:19Z**.

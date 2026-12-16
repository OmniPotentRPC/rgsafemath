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
     - **5**
     - crates.io + PyPI + GitHub
   * - **GitHub Community**
     - **1 stars | 0 forks**
     - 5 releases (v0.5.0)
   * - **Scholarly Citations**
     - **0**
     - 0 tracked DOI(s)
   * - **Docs Traffic (30d)**
     - **2 views**
     - 2 visitor-days (Antics)

.. figure:: /_static/adoption_summary.svg
   :alt: Bar chart of rgsafemath cumulative downloads by distribution channel
   :align: center
   :width: 100%

   Cumulative tracked downloads as of 2026-12-16 UTC (updated weekly via GitHub Actions).

Package Registries & Releases
-----------------------------

.. table::

    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+---------------------+
    | Channel                                                                   | Package / Artifact              | Latest     | Total Downloads | Recent / Notes      |
    +===========================================================================+=================================+============+=================+=====================+
    | `crates.io <https://crates.io/crates/rgsafemath-core>`_                   | ``rgsafemath-core``             | ``n/a``    |               0 | 0 (90d), 0 versions |
    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+---------------------+
    | `PyPI <https://pypi.org/project/rgsafemath/>`_                            | ``rgsafemath``                  | ``n/a``    |               0 | 0 (30d), 0 releases |
    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+---------------------+
    | `GitHub Releases <https://github.com/OmniPotentRPC/rgsafemath/releases>`_ | ``Release assets & installers`` | ``v0.5.0`` |               5 | 5 tagged releases   |
    +---------------------------------------------------------------------------+---------------------------------+------------+-----------------+---------------------+

Documentation Traffic
---------------------

Documentation pages on ``rgsafemath.rgoswami.me`` use cookieless,
privacy-respecting `Antics <https://antics.turtletech.us/>`_ analytics.
View the live read-only public dashboard: `Antics public dashboard <https://antics.turtletech.us/share/5cfd7f90-5d0f-4d97-a4f4-2c9640dfd9f2>`_.

.. table::

    +-----------------------+-------+
    | Metric (30d snapshot) | Count |
    +=======================+=======+
    | Visitor-days          |     2 |
    +-----------------------+-------+
    | Pageviews             |     2 |
    +-----------------------+-------+

.. table::

    +-------------------------+--------------+-----------+
    | Top Documentation Pages | Visitor-days | Pageviews |
    +=========================+==============+===========+
    | ``/``                   |            1 |         1 |
    +-------------------------+--------------+-----------+

Updating These Statistics
-------------------------

This page and
``docs/source/_static/stats.json`` are regenerated automatically each week by ``.github/workflows/update_stats.yml``
using ``TurtleTech-ehf/meerkat``.
Last updated: **2026-12-16T15:59:43Z**.

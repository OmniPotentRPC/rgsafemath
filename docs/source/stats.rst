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
     - **6,281**
     - crates.io + PyPI + GitHub
   * - **GitHub Community**
     - **2 stars | 0 forks**
     - 14 releases (v0.10.1)
   * - **Scholarly Citations**
     - **0**
     - 0 tracked DOI(s)
   * - **Docs Traffic (30d)**
     - **50 views**
     - 46 visitor-days (Antics)

.. figure:: /_static/adoption_summary.svg
   :alt: Bar chart of rgsafemath cumulative downloads by distribution channel
   :align: center
   :width: 100%

   Cumulative tracked downloads as of 2026-12-21 UTC (updated weekly via GitHub Actions).

Package Registries & Releases
-----------------------------

.. table::

    +---------------------------------------------------------------------------+---------------------------------+-------------+-----------------+-------------------------+
    | Channel                                                                   | Package / Artifact              | Latest      | Total Downloads | Recent / Notes          |
    +===========================================================================+=================================+=============+=================+=========================+
    | `crates.io <https://crates.io/crates/rgsafemath-core>`_                   | ``rgsafemath-core``             | ``0.10.1``  | 3,428           | 3,428 (90d), 9 versions |
    +---------------------------------------------------------------------------+---------------------------------+-------------+-----------------+-------------------------+
    | `crates.io <https://crates.io/crates/rgsafemath-capi>`_                   | ``rgsafemath-capi``             | ``0.10.1``  | 101             | 101 (90d), 9 versions   |
    +---------------------------------------------------------------------------+---------------------------------+-------------+-----------------+-------------------------+
    | `PyPI <https://pypi.org/project/rgsafemath/>`_                            | ``rgsafemath``                  | ``0.10.1``  | 2,699           | 2,699 (30d), 7 releases |
    +---------------------------------------------------------------------------+---------------------------------+-------------+-----------------+-------------------------+
    | `GitHub Releases <https://github.com/OmniPotentRPC/rgsafemath/releases>`_ | ``Release assets & installers`` | ``v0.10.1`` | 53              | 14 tagged releases      |
    +---------------------------------------------------------------------------+---------------------------------+-------------+-----------------+-------------------------+

Documentation Traffic
---------------------

Documentation pages on ``rgsafemath.rgoswami.me`` use cookieless,
privacy-respecting `Antics <https://antics.turtletech.us/>`_ analytics.
View the live read-only public dashboard: `Antics public dashboard <https://antics.turtletech.us/share/5cfd7f90-5d0f-4d97-a4f4-2c9640dfd9f2>`_.

.. table::

    +-----------------------+-------+
    | Metric (30d snapshot) | Count |
    +=======================+=======+
    | Visitor-days          |    46 |
    +-----------------------+-------+
    | Pageviews             |    50 |
    +-----------------------+-------+

.. table::

    +-------------------------+--------------+-----------+
    | Top Documentation Pages | Visitor-days | Pageviews |
    +=========================+==============+===========+
    | ``/``                   |           24 |        28 |
    +-------------------------+--------------+-----------+
    | ``Crawler``             |           16 |        18 |
    +-------------------------+--------------+-----------+
    | ``/genindex.html``      |            1 |         1 |
    +-------------------------+--------------+-----------+
    | ``/citation.html``      |            1 |         1 |
    +-------------------------+--------------+-----------+
    | ``/stats.html``         |            1 |         1 |
    +-------------------------+--------------+-----------+

Updating These Statistics
-------------------------

This page and
``docs/source/_static/stats.json`` are regenerated automatically each week by ``.github/workflows/update_stats.yml``
using ``TurtleTech-ehf/meerkat``.
Last updated: **2026-12-21T13:57:32Z**.

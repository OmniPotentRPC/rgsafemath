==============================================
HPC clusters with EESSI 2026.06 and stackhands
==============================================


.. contents::

On HPC clusters that mount CernVM-FS EESSI 2026.06, ``rgsafemath`` ships a
self-contained `stackhands <https://supersurf.rgoswami.me/stackhands/>`_
Snakemake workflow (``workflow/Snakefile``) that builds and verifies every
artifact without conda-forge toolchains on compute nodes.
Every build targets the compute node's exact EESSI microarchitecture
(``EESSI_SOFTWARE_SUBDIR``, such as ``x86_64/amd/zen5`` or ``x86_64/amd/zen4``) using
EESSI 2026.06 ``GCC/15.2.0``, ``Rust/1.95.0``, ``OpenMPI/5.0.10``, ``OpenBLAS/0.3.32``,
``hwloc/2.13.0``, and ``RUSTFLAGS="-C target-cpu=native -C linker=gcc"``.

1 Pinned stackhands tools
-------------------------

``config/stackhands-tools.yaml`` pins five static musl binaries by SHA-256 digest
for both ``x86_64`` and ``aarch64``:

- ``eb-local`` (``v3.17.2``): activates pure EESSI 2026.06 development environments
  (``eb-local dev --pure --strict``), audits every ELF binary and shared library
  for host library leakage (``eb-local check``), builds content-addressed
  EasyBuild overlays, and exports, verifies, and publishes relocatable closures.

- ``eessi-arch-guard`` (``v0.7.1``): detects compute-node CPU architecture
  mismatches on heterogeneous clusters and exits with code 78 (``EX_CONFIG``)
  under ``--strict``.

- ``eb-keep-logs`` (``v0.7.1``): captures build stdout/stderr and preserves
  EasyBuild temporary logs when a Slurm job fails.

- ``eb-staged-rebuild`` (``v3.6.1``): performs atomic side-by-side staged rebuilds
  during shared-prefix promotion.

- ``eb-stack`` (``v0.17.1``): solves and shards EasyBuild dependency graphs and
  ingests closure receipts into an RFC 9162 verifiable ledger.

``workflow/tools.smk`` and ``scripts/fetch_stackhands_tools.py`` install the pinned
binaries atomically with ``O_CREAT | O_EXCL | O_NOFOLLOW`` plus ``fsync``, reject
archive symlinks and path traversal, and verify every SHA-256 digest before
compute rules execute.

2 Architecture guard and EESSI purity
-------------------------------------

Every compute rule checks ``eessi-arch-guard`` before evaluating its shell delta
so exit code 78 is never swallowed:

.. code:: bash

    if delta="$(".tools/bin/eessi-arch-guard" --shell --strict)"; then
        eval "$delta"
    else
        exit "$?"
    fi
    export FPATH="${FPATH:-}"
    eval "$(".tools/bin/eb-local" dev --pure --strict \
        GCC/15.2.0 Rust/1.95.0-GCCcore-15.2.0 Meson/1.10.2-GCCcore-15.2.0 \
        Ninja/1.13.2-GCCcore-15.2.0 CMake/4.4.5-GCCcore-15.2.0 \
        pkgconf/2.5.1-GCCcore-15.2.0 OpenMPI/5.0.10-GCC-15.2.0 \
        OpenBLAS/0.3.32-GCC-15.2.0 Python/3.14.2-GCCcore-15.2.0 \
        hwloc/2.13.0-GCCcore-15.2.0 SciPy-bundle/2026.05-gfbf-2026.1 \
        maturin/1.13.1-GCCcore-15.2.0)"
    export PKG_CONFIG_LIBDIR="${PKG_CONFIG_PATH:-}"
    export CMAKE_IGNORE_PREFIX_PATH="/usr;/usr/local"

Meson passes
``--native-file config/eessi_no_host_cmake.ini`` so host ``/usr/lib/cmake`` packages
cannot leak into pure EESSI builds, and ``eb-local check`` audits every built
binary, shared library, and Python extension.
The
``gpu_verify`` rule loads EESSI ``CUDA/13.3.0`` when host injections are installed, and falls back to the node's local CUDA toolkit (``CUDA_HOME``,
``/usr/local/cuda``, or ``/opt/cuda``) paired with an isolated symlink-only NVIDIA driver shim so host ``/usr/lib``
never pollutes the EESSI dynamic loader.

3 Slurm profiles and targets
----------------------------

.. table::

    +-----------------------+------------------------+----------------------------------------------------------------------------------------------------------------------------------------+
    | Profile               | Executor               | Use case                                                                                                                               |
    +=======================+========================+========================================================================================================================================+
    | ``profiles/slurm``    | local (``cores: all``) | Inside an existing Slurm allocation or EESSI workstation                                                                               |
    +-----------------------+------------------------+----------------------------------------------------------------------------------------------------------------------------------------+
    | ``profiles/terra``    | ``cluster-generic``    | Non-accounting Slurm (``sacct`` disabled, ``MinJobAge=30s``) via ``slurm_submit.py`` / ``slurm_status.py`` with atomic ``.rc`` sidecar |
    +-----------------------+------------------------+----------------------------------------------------------------------------------------------------------------------------------------+
    | ``profiles/snellius`` | ``slurm``              | SURF Snellius (``genoa``, ``slurmdbd`` enabled)                                                                                        |
    +-----------------------+------------------------+----------------------------------------------------------------------------------------------------------------------------------------+
    | ``profiles/elja``     | ``slurm``              | IRHPC Elja (``64cpu_256mem``, ``slurmdbd`` enabled)                                                                                    |
    +-----------------------+------------------------+----------------------------------------------------------------------------------------------------------------------------------------+

.. code:: bash

    # Full verification DAG on rg.terra:
    uv run --no-project --with snakemake --with snakemake-executor-plugin-cluster-generic --with pyyaml \
        snakemake -s workflow/Snakefile --profile profiles/terra verify

    # Paired generic vs EESSI native (-C target-cpu=native) A/B benchmark:
    uv run --no-project --with snakemake --with snakemake-executor-plugin-cluster-generic --with pyyaml \
        snakemake -s workflow/Snakefile --profile profiles/terra stackhands_native_ab

    # GPU verification using EESSI CUDA/13.3.0:
    uv run --no-project --with snakemake --with pyyaml \
        snakemake -s workflow/Snakefile --profile profiles/slurm gpu_verify

4 EasyBuild overlay, closures, and RFC 9162 provenance
------------------------------------------------------

``easyconfigs/r/rgsafemath/rgsafemath-0.7.0-GCCcore-15.2.0.eb`` builds
``rgsafemath`` into a content-addressed ``eb-local`` prefix and installs a linked
``rgsafemath-verify`` binary for smoke testing:

.. code:: bash

    uv run --no-project --with snakemake --with pyyaml \
        snakemake -s workflow/Snakefile --profile profiles/slurm \
        --config target=x86_64/amd/zen5 install_easybuild smoke export_closure

Optional ``ledger`` (``eb-stack ledger ingest-closure`` +
``eb-local closure verify --ledger-proof``) and ``publish``
(``eb-local closure publish`` backed by ``eb-staged-rebuild``) targets follow
``stackhands/easybuild-workflow-template``.

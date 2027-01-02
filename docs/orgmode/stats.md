# Usage & Adoption Statistics

Public, aggregate adoption and distribution metrics for `rgsafemath` are refreshed automatically each week from public registry and scholarly APIs. Machine-readable snapshot (including longitudinal history): [stats.json](https://rgsafemath.rgoswami.me/_static/stats.json) / [stats.capnp.bin](https://rgsafemath.rgoswami.me/_static/stats.capnp.bin).

## Package Registries & Releases

| Channel | Package / Artifact | Latest | Total Downloads | Recent / Notes |
|----|----|----|----|----|
| [crates.io](https://crates.io/crates/rgsafemath-capi) | `rgsafemath-capi` | `0.15.0` | 272 | 272 (90d), 14 versions |
| [crates.io](https://crates.io/crates/rgsafemath-core) | `rgsafemath-core` | `0.15.0` | 18,726 | 18,726 (90d), 14 versions |
| [PyPI](https://pypi.org/project/rgsafemath/) | `rgsafemath` | `0.15.0` | 4,899 | 4,899 (30d), 12 releases, 2 dependents |
| [GitHub Releases](https://github.com/OmniPotentRPC/rgsafemath/releases) | `Release assets & installers` | `v0.15.0` | 99 | 18 tagged releases |

## Codebase Composition (tokei)

Measured natively with `tokei`: **161,081** source lines of code across **390** files (6,235 comments, 13,041 blanks).

| Language       | Files | Code   | Comments | Blanks | Share |
|----------------|-------|--------|----------|--------|-------|
| Rust           | 93    | 87,198 | 1,642    | 5,642  | 54.1% |
| Python         | 84    | 20,712 | 510      | 3,180  | 12.9% |
| CUDA           | 8     | 8,942  | 433      | 616    | 5.6%  |
| C++ Header     | 12    | 7,676  | 657      | 638    | 4.8%  |
| C++            | 29    | 6,737  | 344      | 586    | 4.2%  |
| C              | 24    | 6,440  | 256      | 446    | 4.0%  |
| JSON           | 21    | 6,424  | 0        | 0      | 4.0%  |
| Org            | 17    | 3,321  | 7        | 500    | 2.1%  |
| FORTRAN Modern | 4     | 2,598  | 6        | 292    | 1.6%  |
| C Header       | 14    | 2,066  | 375      | 286    | 1.3%  |

Repository health: **666** commits (666 in the last 90d, 666 in 365d), **2** authors, **24** tags (latest `v0.17.0`), **7** CI workflow(s), license `MIT`.

## CHAOSS Sustainability & Security

| Metric                               | Value | Source        |
|--------------------------------------|-------|---------------|
| CHAOSS Bus Factor (50% commit share) | 1     | Local git log |
| New Contributors (90d / 365d)        | 2 / 2 | Local git log |

## FAIR4RS Readiness (7/8)

| Check | Status | Detail |
|----|----|----|
| FRSM-01 (Persistent Identifier (DOI / SWHID)) | MISSING | Add Zenodo/paper DOI or archive in Software Heritage |
| FRSM-02 (Citation Metadata (CITATION.cff / citations.toml)) | PASS | Both CITATION.cff and citations.toml present |
| FRSM-03 (Software Metadata (codemeta.json / package manifest)) | PASS | codemeta.json present |
| FRSM-04 (Open-Source License (SPDX)) | PASS | Detected license: MIT |
| FRSM-05 (Documentation (README & docs/)) | PASS | README and docs/ directory present |
| FRSM-06 (Versioned Releases (Git tags)) | PASS | 24 version tag(s) detected |
| FRSM-07 (Automated Testing / CI) | PASS | 7 GitHub Actions workflow(s) |
| FRSM-08 (Reproducible Lockfile / SBOM Readiness) | PASS | Present: Cargo.lock, pixi.lock |

## Documentation Traffic

Documentation pages on `rgsafemath.rgoswami.me` use cookieless, privacy-respecting [Antics](https://antics.turtletech.us/) analytics. View the live read-only public dashboard: [Antics public dashboard](https://antics.turtletech.us/share/5cfd7f90-5d0f-4d97-a4f4-2c9640dfd9f2).

| Metric (30d snapshot) | Count |
|-----------------------|-------|
| Visitor-days          | 105   |
| Pageviews             | 110   |

| Top Documentation Pages    | Visitor-days | Pageviews |
|----------------------------|--------------|-----------|
| `/`                        | 27           | 32        |
| `Crawler`                  | 28           | 31        |
| `/rustdoc/rgsafemath_core` | 19           | 22        |
| `/rustdoc/rgsafemath`      | 8            | 8         |
| `/stats.html`              | 3            | 3         |

## Updating These Statistics

This page and `docs/source/_static/stats.json` are regenerated automatically each week by `.github/workflows/update_stats.yml` using `TurtleTech-ehf/meerkat`. Last updated: **2026-12-28T15:19:20Z**.

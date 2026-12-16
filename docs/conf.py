"""Sphinx configuration for the rgsafemath documentation site."""

from __future__ import annotations

import os
from pathlib import Path

project = "rgsafemath"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"
version = "0.5.1"
release = "0.5.1"

extensions = [
    "sphinxcontrib.bibtex",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_ookcite",
]

# Prefer native Org-mode parsing when orgmunge is installed; otherwise Sphinx
# builds from the ox-rst exported tree under docs/source (see docs/export.el).
try:
    import orgmunge  # noqa: F401

    extensions.append("orgmunge.sphinx")
    source_suffix = {
        ".rst": "restructuredtext",
        ".org": "org",
    }
except ImportError:
    source_suffix = {
        ".rst": "restructuredtext",
    }

try:
    import sphinxcontrib_rust  # noqa: F401
    import sphinx_rustdoc_postprocess  # noqa: F401

    extensions.extend(["sphinxcontrib_rust", "sphinx_rustdoc_postprocess"])
except ImportError:
    pass

try:
    import sphinx_sitemap  # noqa: F401

    extensions.append("sphinx_sitemap")
except ImportError:
    pass

_DOCS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DOCS_DIR.parent

templates_path = ["source/_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "ford.md",
    "doxygen-html",
    "doxygen-xml",
]

# -- sphinxcontrib-bibtex (backed by OokCite `rgsafemath-docs` collection) ---
bibtex_bibfiles = ["source/references.bib"]
bibtex_default_style = "unsrt"

# -- sphinxcontrib-rust & sphinx-rustdoc-postprocess -------------------------
rust_crates = {
    "rgsafemath_core": str(_REPO_ROOT / "crates" / "rgsafemath-core"),
}
rust_doc_dir = str(_DOCS_DIR / "source" / "crates")
rust_rustdoc_fmt = "rst"
rust_generate_mode = "always"

rustdoc_postprocess_toctree_target = "reference/rust-api.rst"
rustdoc_postprocess_toctree_rst = """
Rust API
--------

.. toctree::
   :maxdepth: 2

   ../crates/rgsafemath_core/lib
"""

# -- Intersphinx -------------------------------------------------------------
intersphinx_timeout = 5
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "rgpot": ("https://rgpot.rgoswami.me", None),
    "rgmin": ("https://rgmin.rgoswami.me", None),
    "rgsaddle": ("https://rgsaddle.rgoswami.me", None),
}

# -- HTML output (Shibuya theme) ---------------------------------------------
html_theme = "shibuya"
html_title = "rgsafemath"
html_baseurl = "https://rgsafemath.rgoswami.me/"
sitemap_url_scheme = "{link}"

html_static_path = ["source/_static"] if (_DOCS_DIR / "source" / "_static").exists() else []
html_css_files = ["custom.css"]
html_favicon = "source/_static/favicon.svg"
html_extra_path = [
    str(p)
    for p in (_DOCS_DIR / "robots.txt", _DOCS_DIR / "llms.txt", _DOCS_DIR / "llms-full.txt")
    if p.exists()
]

html_context = {
    "source_type": "github",
    "source_user": "OmniPotentRPC",
    "source_repo": "rgsafemath",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
}

html_theme_options = {
    "accent_color": "amber",
    "color_mode": "dark",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "github_url": "https://github.com/OmniPotentRPC/rgsafemath",
    "nav_links": [
        {"title": "Ozaki-II & Hardware", "url": "explanation/ozaki_and_hardware"},
        {"title": "Tutorials", "url": "tutorials/getting_started_rust"},
        {"title": "How-to", "url": "howto/fp_contraction_guards"},
        {"title": "Reference", "url": "reference/kernels"},
        {"title": "Theory", "url": "explanation/architecture_and_math"},
        {"title": "Stats", "url": "stats"},
        {
            "title": "API",
            "children": [
                {
                    "title": "Rust API (rustdoc)",
                    "url": "https://rgsafemath.rgoswami.me/rustdoc/rgsafemath_core/",
                    "summary": "Generated rustdoc for rgsafemath-core",
                    "external": True,
                },
                {
                    "title": "C / C++20 API (Doxygen)",
                    "url": "https://rgsafemath.rgoswami.me/c-api/",
                    "summary": "Stable C11 ABI (rgsafemath.h) and C++20 wrapper (rgsafemath.hpp)",
                    "external": True,
                },
                {
                    "title": "Fortran API (FORD)",
                    "url": "https://rgsafemath.rgoswami.me/fortran/",
                    "summary": "iso_c_binding interface (rgsafemath_ffi.f90) and Fortran 2008 module",
                    "external": True,
                },
            ],
        },
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "rgdesc",
                    "url": "https://rgdesc.rgoswami.me",
                    "summary": "Atomistic structural descriptors (SOAP, ACE, pair)",
                },
                {
                    "title": "rgmin",
                    "url": "https://rgmin.rgoswami.me",
                    "summary": "Local first-order minimization over eindir objectives",
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me",
                    "summary": "Potential-energy library and Cap'n Proto RPC server",
                },
                {
                    "title": "rgsaddle",
                    "url": "https://rgsaddle.rgoswami.me",
                    "summary": "Band, minimum-mode, and IRC saddle sessions over rgmin",
                },
                {
                    "title": "GPRidge",
                    "url": "https://gpridge.rgoswami.me",
                    "summary": "Gaussian-process surrogate engine using Q16.112 GPU Cholesky",
                },
                {
                    "title": "amsel",
                    "url": "https://github.com/lode-org/amsel",
                    "summary": "Certified sparse and dense numerical linear algebra",
                },
                {
                    "title": "rsx-rs",
                    "url": "https://rsx.rgoswami.me",
                    "summary": "Exact Gram and certified statistical genetics kernels",
                },
            ],
        },
    ],
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ],
}

copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

linkcheck_ignore = [
    r"https://doi\.org/.*",
    r"https://rgsafemath\.rgoswami\.me/(rustdoc|c-api|fortran)/.*",
]


def _edit_org_source(app, pagename, templatename, context, doctree) -> None:
    """Point 'Edit this page' to the Org-mode source rather than generated RST."""
    org = _DOCS_DIR / "orgmode" / f"{pagename}.org"
    if not org.is_file():
        context["edit_source_link"] = lambda filename: None
        return
    url = (
        "https://github.com/"
        f"{html_context['source_user']}/{html_context['source_repo']}/blob/"
        f"{html_context['source_version']}{html_context['source_docs_path']}"
        f"{pagename}.org"
    )
    context["edit_source_link"] = lambda filename: url


def _sync_llms_files(app, exception) -> None:
    """Ensure llms.txt and llms-full.txt are present in the built HTML root."""
    if exception is not None or app.builder.format != "html":
        return
    outdir = Path(app.outdir)
    for name in ("llms.txt", "llms-full.txt"):
        src = _DOCS_DIR / name
        if src.exists():
            dst = outdir / name
            if not dst.exists() or os.path.getmtime(src) > os.path.getmtime(dst):
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def setup(app) -> None:
    app.connect("html-page-context", _edit_org_source, priority=900)
    app.connect("build-finished", _sync_llms_files)

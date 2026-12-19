"""Sphinx configuration for the rgsafemath documentation site."""

from __future__ import annotations

import json
import os
import re
import tomllib
from pathlib import Path

project = "rgsafemath"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"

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
version = tomllib.loads((_REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"][
    "package"
]["version"]
release = version

templates_path = ["source/_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "ford.md",
    "doxygen-html",
    "doxygen-xml",
]

# The interactive reading list complements the full manual bibliography.
ookcite_collections = {"rgsafemath": "fJ2i8vKraLui"}
ookcite_strict = True
ookcite_timeout = 25.0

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
    "rgconf": ("https://rgconf.rgoswami.me", None),
    "rgdesc": ("https://rgdesc.rgoswami.me", None),
}

# -- HTML output (Shibuya theme) ---------------------------------------------
html_theme = "shibuya"
html_title = "rgsafemath"
html_baseurl = "https://rgsafemath.rgoswami.me/"
sitemap_url_scheme = "{link}"
sitemap_excludes = ["search.html", "genindex.html"]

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
                    "title": "Research Portal",
                    "url": "https://research.rgoswami.me/software/",
                    "summary": "Catalog of research software",
                },
                {
                    "title": "SciMap",
                    "url": "https://scimap.rgoswami.me/",
                    "summary": "Cross-section of repositories, features, and dependencies",
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org/",
                    "summary": "Adaptive kinetic Monte Carlo for long-timescale dynamics",
                },
                {
                    "title": "GPRidge",
                    "url": "https://gpridge.rgoswami.me/",
                    "summary": "Gaussian-process surrogate engine using Q16.112 GPU Cholesky",
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me/",
                    "summary": "Potential-energy library and Cap'n Proto RPC server",
                },
                {
                    "title": "rgconf",
                    "url": "https://rgconf.rgoswami.me/",
                    "summary": "Layered Cap'n Proto configuration and RFC 9162 provenance",
                },
                {
                    "title": "d-SEAMS",
                    "url": "https://docs.dseams.info/",
                    "summary": "Ice, clathrate, and ring topology for molecular simulation",
                },
                {
                    "title": "rgpycrumbs",
                    "url": "https://rgpycrumbs.rgoswami.me/",
                    "summary": "Analytical and computational suite for chemical physics",
                },
                {
                    "title": "chemparseplot",
                    "url": "https://chemparseplot.rgoswami.me/",
                    "summary": "Parsers and plots for computational chemistry output",
                },
                {
                    "title": "anneal",
                    "url": "https://anneal.rgoswami.me/",
                    "summary": "Simulated annealing and quenching components",
                },
                {
                    "title": "rsx-rs",
                    "url": "https://rsx.rgoswami.me/",
                    "summary": "Exact Gram and certified statistical genetics kernels",
                },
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
                    "title": "rgsaddle",
                    "url": "https://rgsaddle.rgoswami.me",
                    "summary": "Band, minimum-mode, and IRC saddle sessions over rgmin",
                },
                {
                    "title": "cpmdc",
                    "url": "https://cpmdc.rgoswami.me/",
                    "summary": "Stable C ABI and Cap'n Proto interface for embedding OpenCPMD",
                },
                {
                    "title": "amsel",
                    "url": "https://github.com/lode-org/amsel",
                    "summary": "Certified sparse and dense numerical linear algebra",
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


_SITE_ORIGIN = "https://rgsafemath.rgoswami.me/"
_DESCRIPTION_LIMIT = 155
_DEFAULT_DESCRIPTION = (
    "Certified IEEE-754 compensated floating-point, Q16.112 Ozaki Scheme II "
    "GEMM, Sollya elementary kernels, and rank-invariant ReproAcc."
)
_PUNCT_TO_ASCII = str.maketrans(
    {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u00a0": " ",
        "\u2212": "-",
    }
)
# Grounded in docs/orgmode/explanation/ozaki_and_hardware.org.
_OZAKI_FAQ = (
    (
        "Is rgsafemath just FP64 emulation?",
        "No. rgsafemath is not just FP64 matrix emulation. Six of its seven "
        "layers run natively without modular emulation: SIMD error-free "
        "transformations, rank-invariant ReproAcc reductions, Sollya/AAA-Mobius "
        "special functions, Kahan/SIAM scalar safety primitives, interval and "
        "dyadic certification, and polyglot bindings. Modular INT8 emulation is "
        "only Layer 7 (Q16.112 CRT GEMM and GPU-resident blocked Cholesky).",
    ),
    (
        "How does rgsafemath Layer 7 differ from standard floating-point Ozaki Scheme II?",
        "Standard floating-point Ozaki Scheme II reconstructs the Chinese "
        "Remainder Theorem with FP64 or double-double fma, rint, and ldexp. On "
        "1:64-FP64 GPUs that reconstruction stalls on the FP64 pipe, and "
        "floating-point rounding is not bit-exact across architectures. "
        "rgsafemath Layer 7 accumulates the CRT in exact 128-bit Q16.112 "
        "fixed-point with 39-bit Barrett reduction, with zero FP64 and zero "
        "integer division inside the modulus loop, and 0-bit identical results "
        "across CUDA, HIP, Intel AMX, and AMD Zen 5 VNNI.",
    ),
    (
        "Which hardware instructions beyond matrix-multiply-accumulate (MMA) are supported in rgsafemath?",
        "Beyond matrix-multiply-accumulate, rgsafemath uses NVIDIA IMMA, AMD "
        "CDNA2 MFMA, Intel AMX _tile_dpbssd, AMD Zen 5 AVX-512 VNNI vpdpbusd, "
        "and AVX-512F/AVX2 vpmuludq plus vpaddq. The Q16.112 Barrett CRT "
        "(__umul64hi, 39-bit shifts, __clzll), Cauchy-Schwarz L2 scaling on "
        "FP32 FMA, integer ReproAcc superaccumulators, and the bulk of "
        "GPU-resident blocked Cholesky bypass the 1:64 FP64 pipe. Elementary "
        "and special functions stay on explicit non-contracted FP64.",
    ),
)


def _ascii_text(text: str) -> str:
    """Collapse whitespace and keep the description in ASCII."""
    text = text.translate(_PUNCT_TO_ASCII)
    text = "".join(ch if ord(ch) < 128 else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


_DANGLING_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "such",
    "than",
    "the",
    "to",
    "with",
}


def _tidy_clip(window: str) -> str:
    """Drop an open parenthetical and a trailing function word."""
    if window.count("(") > window.count(")"):
        cut = window.rfind("(")
        if cut >= 40:
            window = window[:cut]
    window = window.rstrip(" ,;:-")
    words = window.split(" ")
    while len(words) > 6 and words[-1].strip(" ,;:").casefold() in _DANGLING_WORDS:
        words.pop()
    return " ".join(words).rstrip(" ,;:-")


def _clip_description(text: str, limit: int = _DESCRIPTION_LIMIT) -> str:
    """Clip on a sentence boundary, else on a word boundary."""
    text = _ascii_text(text)
    if len(text) <= limit:
        return text
    window = text[:limit]
    sentence_at = -1
    for idx, ch in enumerate(window):
        if ch in ".!?" and idx >= 40:
            nxt = window[idx + 1] if idx + 1 < len(window) else " "
            if nxt.isspace() or idx + 1 == len(window):
                sentence_at = idx
    if sentence_at >= 40:
        return _tidy_clip(window[: sentence_at + 1].strip())
    space = window.rfind(" ")
    if space >= 40:
        return _tidy_clip(window[:space])
    return _tidy_clip(window)


def _is_boilerplate(text: str) -> bool:
    folded = text.casefold()
    if not folded:
        return False
    if folded == _ascii_text(_DEFAULT_DESCRIPTION).casefold():
        return True
    markers = (
        "certified ieee-754 numerical kernels, zero-fp64-loop",
        "certified ieee-754 compensated floating-point, zero-fp64-loop q16.112 ozaki scheme ii crt gemm/cholesky across 8 architectures",
    )
    return any(folded.startswith(marker) for marker in markers)


def _meta_description(context: dict) -> str:
    meta = context.get("meta")
    if not isinstance(meta, dict):
        meta = {}
        context["meta"] = meta
    raw = meta.get("description", "")
    if isinstance(raw, (list, tuple)):
        raw = " ".join(str(part) for part in raw)
    return _ascii_text(str(raw))


def _first_paragraph(doctree) -> str:
    if doctree is None:
        return ""
    from docutils import nodes

    paragraphs = (
        doctree.findall(nodes.paragraph)
        if hasattr(doctree, "findall")
        else doctree.traverse(nodes.paragraph)
    )
    for node in paragraphs:
        parent = getattr(node, "parent", None)
        if parent is not None and parent.__class__.__name__ in {"caption", "legend"}:
            continue
        text = _ascii_text(node.astext())
        if len(text) < 40 or len(text.split()) < 6:
            continue
        return text
    return ""


def _faq_jsonld() -> str:
    payload = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": question,
                "acceptedAnswer": {"@type": "Answer", "text": answer},
            }
            for question, answer in _OZAKI_FAQ
        ],
    }
    return json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")


def _inject_seo_context(app, pagename, templatename, context, doctree) -> None:
    """Set the canonical URL, a page description, and the Ozaki FAQ graph."""
    del app, templatename
    if pagename == "index":
        canonical = _SITE_ORIGIN
    else:
        canonical = f"{_SITE_ORIGIN}{pagename}.html"
    paragraph = _first_paragraph(doctree)
    meta_desc = _meta_description(context)
    if paragraph and (not meta_desc or (pagename != "index" and _is_boilerplate(meta_desc))):
        chosen = paragraph
    elif meta_desc:
        chosen = meta_desc
    elif paragraph:
        chosen = paragraph
    else:
        chosen = _DEFAULT_DESCRIPTION
    description = _clip_description(chosen) or _clip_description(_DEFAULT_DESCRIPTION)
    meta = context.get("meta")
    if not isinstance(meta, dict):
        meta = {}
        context["meta"] = meta
    meta["description"] = description
    context["rgsafemath_description"] = description
    context["rgsafemath_canonical_url"] = canonical
    if pagename == "explanation/ozaki_and_hardware":
        context["rgsafemath_faq_jsonld"] = _faq_jsonld()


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


def _keep_content_ids(app, doctree, docname):
    """Keep permalinks on tables and equations inside Shibuya scroll containers."""
    from docutils import nodes

    for box in doctree.findall(nodes.container):
        if len(box) != 1 or not box["ids"]:
            continue
        if not {"table-wrapper", "math-wrapper"}.intersection(box["classes"]):
            continue
        child = box[0]
        if isinstance(child, (nodes.table, nodes.math_block)):
            box["ids"] = [key for key in box["ids"] if key not in child["ids"]]


def setup(app) -> None:
    app.connect("doctree-resolved", _keep_content_ids)
    app.connect("html-page-context", _inject_seo_context)
    app.connect("html-page-context", _edit_org_source, priority=900)
    app.connect("build-finished", _sync_llms_files)

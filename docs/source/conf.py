"""Sphinx configuration for the rgsafemath documentation site."""

from __future__ import annotations

from pathlib import Path

# A rebuild finds a generated CITATION.cff beside this file as well.
meerkat_repo_root = str(Path(__file__).resolve().parents[2])

extensions = [
    "sphinxcontrib.bibtex",
    "sphinx_ookcite",
    "meerkat.sphinx_site",
]

copyright = "2026--present, Rohit Goswami"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

ookcite_collections = {"rgsafemath": "fJ2i8vKraLui"}
ookcite_strict = True
ookcite_timeout = 25.0

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"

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

html_favicon = "_static/favicon.svg"
html_theme_options = {
    "accent_color": "amber",
    "color_mode": "dark",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
}

meerkat_api_pages = {
    "rustdoc": "target/doc",
    "c-api": "docs/_build/doxygen/html",
    "fortran": "docs/_build/ford",
}

meerkat_nav_links = [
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
                "url": "rustdoc/rgsafemath_core/index.html",
                "resource": True,
                "summary": "Generated rustdoc for rgsafemath-core",
            },
            {
                "title": "C / C++20 API (Doxygen)",
                "url": "c-api/index.html",
                "resource": True,
                "summary": "Stable C11 ABI (rgsafemath.h) and C++20 wrapper (rgsafemath.hpp)",
            },
            {
                "title": "Fortran API (FORD)",
                "url": "fortran/index.html",
                "resource": True,
                "summary": "iso_c_binding interface (rgsafemath_ffi.f90) and Fortran 2008 module",
            },
        ],
    },
]

meerkat_programming_languages = [
    "Rust",
    "C",
    "C++",
    "Fortran",
    "Python",
    "CUDA",
    "HIP",
]

meerkat_faq_pages = {
    "explanation/ozaki_and_hardware": [
        {
            "question": "Is rgsafemath just FP64 emulation?",
            "answer": "No. rgsafemath is not just FP64 matrix emulation. Six of its seven "
            "layers run natively without modular emulation: SIMD error-free "
            "transformations, rank-invariant ReproAcc reductions, Sollya/AAA-Mobius "
            "special functions, Kahan/SIAM scalar safety primitives, interval and "
            "dyadic certification, and polyglot bindings. Modular INT8 emulation is "
            "only Layer 7 (Q16.112 CRT GEMM and GPU-resident blocked Cholesky).",
        },
        {
            "question": "How does rgsafemath Layer 7 differ from standard floating-point Ozaki Scheme II?",
            "answer": "Standard floating-point Ozaki Scheme II reconstructs the Chinese "
            "Remainder Theorem with FP64 or double-double fma, rint, and ldexp. On "
            "1:64-FP64 GPUs that reconstruction stalls on the FP64 pipe, and "
            "floating-point rounding is not bit-exact across architectures. "
            "rgsafemath Layer 7 accumulates the CRT in exact 128-bit Q16.112 "
            "fixed-point with 39-bit Barrett reduction, with zero FP64 and zero "
            "integer division inside the modulus loop, and 0-bit identical results "
            "across CUDA, HIP, Intel AMX, and AMD Zen 5 VNNI.",
        },
        {
            "question": "Which hardware instructions beyond matrix-multiply-accumulate (MMA) are supported in rgsafemath?",
            "answer": "Beyond matrix-multiply-accumulate, rgsafemath uses NVIDIA IMMA, AMD "
            "CDNA2 MFMA, Intel AMX _tile_dpbssd, AMD Zen 5 AVX-512 VNNI vpdpbusd, "
            "and AVX-512F/AVX2 vpmuludq plus vpaddq. The Q16.112 Barrett CRT "
            "(__umul64hi, 39-bit shifts, __clzll), Cauchy-Schwarz L2 scaling on "
            "FP32 FMA, integer ReproAcc superaccumulators, and the bulk of "
            "GPU-resident blocked Cholesky bypass the 1:64 FP64 pipe. Elementary "
            "and special functions stay on explicit non-contracted FP64.",
        },
    ],
}

copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

linkcheck_ignore = [
    r"https://doi\.org/.*",
    r"https://rgsafemath\.rgoswami\.me/(rustdoc|c-api|fortran)/.*",
]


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


def _repair_api_docs(app, exception) -> None:
    """Fix Doxygen index anchors and absolute FORD links in the built site."""
    if exception is not None:
        return
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "repair_api_docs.py"
    spec = importlib.util.spec_from_file_location("repair_api_docs", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    site = Path(app.outdir)
    if (site / "c-api").is_dir():
        module.repair_doxygen(site / "c-api")
    if (site / "fortran").is_dir():
        module.repair_ford(site / "fortran")


def setup(app) -> None:
    app.connect("doctree-resolved", _keep_content_ids)
    # Run after the API pages have been copied into the site.
    app.connect("build-finished", _repair_api_docs, priority=900)

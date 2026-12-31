"""WebAssembly checks the shell scripts call.

``rustc-at-least`` checks the compiler version.
``sha256`` prints one wheel digest.
``entries-agree`` compares the public numeric entries.
``extract-headers`` unpacks the jaxlib and torch include trees.
``ffi-bits`` compares the XLA and Torch logs with native bits.
``capnp-match`` compares Cap'n Proto frames.
``enzyme-match`` compares Enzyme derivatives.
``mlir-rewrite`` retargets an MLIR module to wasm32.
``mlir-match`` compares the certified MLIR kernels.
``gpridge-match`` compares the webassembly CPU ridge run with native.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import shutil
import struct
import subprocess
import sys
import zipfile


def rustc_at_least(minimum: str, extra: str = "") -> None:
    """Exit when ``rustc`` is older than ``minimum``."""
    want = tuple(int(part) for part in minimum.split("."))
    rustc = shutil.which("rustc")
    if rustc is None:
        sys.exit("rustc is not on PATH")
    line = subprocess.check_output([rustc, "--version"], text=True).split()
    got = tuple(int(part) for part in line[1].split(".")[:3])
    if got < want:
        suffix = f"; {extra}" if extra else ""
        sys.exit(f"rustc {line[1]} is older than {minimum}{suffix}")
    print(f"rustc {line[1]}")


def sha256(path: str) -> None:
    """Print the SHA-256 of one wheel."""
    print(hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest())


def entries_agree(native_path: str, wasm_path: str) -> None:
    """Exit 1 when the public numeric entries differ."""
    native = json.loads(pathlib.Path(native_path).read_text(encoding="utf-8"))
    wasm = json.loads(pathlib.Path(wasm_path).read_text(encoding="utf-8"))
    if native["numeric"] != wasm["numeric"]:
        native_keys = set(native["numeric"])
        wasm_keys = set(wasm["numeric"])
        print("only native", sorted(native_keys - wasm_keys))
        print("only wasm", sorted(wasm_keys - native_keys))
        for key in sorted(native_keys & wasm_keys):
            if native["numeric"][key] != wasm["numeric"][key]:
                print("differ", key)
                print(" native", native["numeric"][key])
                print(" wasm", wasm["numeric"][key])
        raise SystemExit(1)
    print(f"public numeric entries agree: {len(native['numeric'])}")


def extract_headers(work: str) -> None:
    """Unpack jaxlib and torch include trees from the downloaded wheels."""
    root = pathlib.Path(work)
    (root / "jaxlib").mkdir(parents=True, exist_ok=True)
    (root / "torch").mkdir(parents=True, exist_ok=True)
    for wheel in (root / "wheels").glob("*.whl"):
        dest = root / ("jaxlib" if wheel.name.startswith("jaxlib") else "torch")
        with zipfile.ZipFile(wheel) as archive:
            for info in archive.infolist():
                header = (
                    "/include/" in info.filename
                    or info.filename.startswith("jaxlib/include")
                    or info.filename.startswith("torch/include")
                )
                if header:
                    archive.extract(info, dest)
    print("headers extracted")


def _bits(value: object) -> str:
    return struct.pack("<d", float(value)).hex()  # type: ignore[arg-type]


def ffi_bits(native_path: str, jax_path: str, torch_path: str) -> None:
    """Compare the XLA and Torch wasm logs with the native bit log."""
    native: dict[str, str] = {}
    for line in pathlib.Path(native_path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("note ") or stripped.startswith("called "):
            continue
        key, _, rest = stripped.partition(" ")
        native[key] = rest
    required = {
        jax_path: [
            "sum2",
            "sum2_overflow",
            "repro_sum",
            "sum2_rows",
            "repro_sum_rows",
            "dot2_rows",
            "repro_dot_rows",
            "erfcx",
            "erfcx_deriv",
            "lambert_w0",
            "log_sum_exp",
            "log_sum_exp_rows",
            "ozaki2",
            "ozaki2_batch",
            "dot2",
            "repro_dot",
        ],
        torch_path: [
            "sum2",
            "sum2_overflow",
            "repro_sum",
            "dot2",
            "repro_dot",
            "erfcx",
            "erfcx_deriv",
            "lambert_w0",
            "log_sum_exp",
            "ozaki2",
            "gemm_residual",
            "sum2_bf16",
            "sum2_rows",
            "sum2_cols",
            "mean2_cols",
            "dot2_rows",
            "mean2_by",
            "log_sum_exp_rows",
            "log_softmax_cols",
            "as_float64",
            "sum2_zero_rows",
            "as_float64_zero",
        ],
    }
    notes = {
        jax_path: "note XLA FFI handler ABI, not a JAX runtime",
        torch_path: "note stable ABI shim; libtorch did not run",
    }
    fail = 0
    for path, keys in required.items():
        text = pathlib.Path(path).read_text(encoding="utf-8")
        if notes[path] not in text:
            print("missing note in", path)
            fail = 1
        got: dict[str, str] = {}
        for line in text.splitlines():
            if line.startswith("note ") or line.startswith("called ") or not line.strip():
                continue
            key, _, rest = line.partition(" ")
            got[key] = rest
        for key in keys:
            if key not in got:
                print("missing", key, "in", path)
                fail = 1
            elif got[key] != native.get(key):
                print("mismatch", key)
                print(" native", native.get(key))
                print(" wasm  ", got[key])
                fail = 1
            else:
                print("match", path.rsplit("/", 1)[-1], key, got[key])
    torch_text = pathlib.Path(torch_path).read_text(encoding="utf-8")
    if "note cuda compiled 0" not in torch_text:
        print("cuda was compiled into the stable ABI object")
        fail = 1
    sys.exit(fail)


def capnp_match(native_path: str, wasm_path: str) -> None:
    """Exit when the Cap'n Proto frames differ."""

    def last(path: str) -> dict[str, object]:
        lines = [
            line
            for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
            if line.startswith("{")
        ]
        if not lines:
            raise SystemExit("no json in " + path)
        return json.loads(lines[-1])

    native = last(native_path)
    wasm = last(wasm_path)
    if not native["capnp_ok"] or not wasm["capnp_ok"]:
        raise SystemExit("capnp_ok is false")
    for key in ("ref_hex", "fwd_hex", "rev_hex"):
        if native[key] != wasm[key]:
            raise SystemExit(f"{key} native {native[key]} wasm {wasm[key]}")
    if native["ref_hex"] != native["fwd_hex"] or native["ref_hex"] != native["rev_hex"]:
        raise SystemExit("serialized merge does not match the reference")
    print("capnp match", native["ref_hex"], "frame_bytes", wasm["frame_bytes"])


def _load_last_json(path: str) -> dict[str, object]:
    text = pathlib.Path(path).read_text(encoding="utf-8").strip().splitlines()[-1]
    return json.loads(text)


def enzyme_match(wasm_path: str, native_path: str) -> None:
    """Exit when an Enzyme derivative differs."""
    wasm = _load_last_json(wasm_path)
    native = _load_last_json(native_path)
    if not wasm.get("enzyme_ok") or not native.get("enzyme_ok"):
        raise SystemExit(f"enzyme_ok wasm={wasm.get('enzyme_ok')} native={native.get('enzyme_ok')}")
    keys = (
        "d_alpha_rev",
        "d_alpha_fwd",
        "d_beta_rev",
        "d_beta_fwd",
        "d_erfcx_enzyme_rev",
        "d_erfcx_enzyme_fwd",
    )
    for key in keys:
        wasm_value = wasm[key]
        native_value = native[key]
        if not isinstance(wasm_value, (int, float)) or not math.isfinite(wasm_value):
            raise SystemExit(f"{key} wasm {wasm_value} native {native_value}")
        if _bits(wasm_value) != _bits(native_value):
            raise SystemExit(f"{key} wasm {wasm_value} native {native_value}")
    print("enzyme wasm derivatives match native")
    for key in keys:
        print(f"{key} {_bits(wasm[key])}")


def mlir_rewrite(src: str, dest: str, layout: str) -> None:
    """Rewrite the MLIR module for wasm32 size_t and the measured data layout."""
    text = pathlib.Path(src).read_text(encoding="utf-8")
    old = "module {"
    if old not in text:
        raise SystemExit("module header not found")
    repl = (
        'module attributes {llvm.target_triple = "wasm32-unknown-emscripten", '
        f'llvm.data_layout = "{layout}"}} {{'
    )
    text = text.replace(old, repl, 1)
    old_decl = """  func.func private @rgsafemath_repro_sum(!llvm.ptr, i64) -> f64
  func.func private @rgsafemath_dot2(!llvm.ptr, !llvm.ptr, i64) -> f64
  func.func private @rgsafemath_log_sum_exp_certified(!llvm.ptr, i64) -> f64
"""
    new_decl = """  func.func private @rgsafemath_repro_sum(!llvm.ptr, i32) -> f64
  func.func private @rgsafemath_dot2(!llvm.ptr, !llvm.ptr, i32) -> f64
  func.func private @rgsafemath_log_sum_exp_certified(!llvm.ptr, i32) -> f64
"""
    old_body = """    %rs = func.call @rgsafemath_repro_sum(%xptr, %n) : (!llvm.ptr, i64) -> f64
    %dp = func.call @rgsafemath_dot2(%xptr, %yptr, %n) : (!llvm.ptr, !llvm.ptr, i64) -> f64
    %lse = func.call @rgsafemath_log_sum_exp_certified(%yptr, %n) : (!llvm.ptr, i64) -> f64
"""
    new_body = """    %nw = arith.trunci %n : i64 to i32
    %rs = func.call @rgsafemath_repro_sum(%xptr, %nw) : (!llvm.ptr, i32) -> f64
    %dp = func.call @rgsafemath_dot2(%xptr, %yptr, %nw) : (!llvm.ptr, !llvm.ptr, i32) -> f64
    %lse = func.call @rgsafemath_log_sum_exp_certified(%yptr, %nw) : (!llvm.ptr, i32) -> f64
"""
    if old_decl not in text or old_body not in text:
        raise SystemExit("wasm size_t rewrite did not match the MLIR")
    text = text.replace(old_decl, new_decl, 1).replace(old_body, new_body, 1)
    pathlib.Path(dest).write_text(text, encoding="utf-8")


def mlir_match(wasm_path: str, native_path: str) -> None:
    """Exit when a certified MLIR kernel differs."""
    wasm = _load_last_json(wasm_path)
    native = _load_last_json(native_path)
    if not wasm.get("mlir_ok") or not native.get("mlir_ok"):
        raise SystemExit(f"mlir_ok wasm={wasm.get('mlir_ok')} native={native.get('mlir_ok')}")
    for key in ("mlir_cert_rate", "mlir_cert_pack"):
        if _bits(wasm[key]) != _bits(native[key]):
            raise SystemExit(f"{key} wasm {wasm[key]} native {native[key]}")
    print("mlir wasm certified kernels match native")
    print(f"mlir_cert_rate {_bits(wasm['mlir_cert_rate'])}")
    print(f"mlir_cert_pack {_bits(wasm['mlir_cert_pack'])}")


def gpridge_match(host_path: str, wasm_path: str) -> None:
    """Exit when the webassembly CPU ridge run differs from the native CPU run."""
    host = json.loads(pathlib.Path(host_path).read_text(encoding="utf-8"))
    wasm = json.loads(pathlib.Path(wasm_path).read_text(encoding="utf-8"))
    for doc, name in ((host, "host"), (wasm, "wasm")):
        if doc.get("backend") != "webassembly-cpu" or doc.get("cuda") is not False:
            raise SystemExit(
                f"{name} is not the webassembly cpu backend: "
                f"{doc.get('backend')!r} cuda={doc.get('cuda')!r}"
            )
        if "CUDA device path was not used" not in doc.get("note", ""):
            raise SystemExit(f"{name} note does not say the CUDA device path was not used")
    if len(host["runs"]) != len(wasm["runs"]) or not host["runs"]:
        raise SystemExit("run count differs")
    skip = {"native_wall_ms", "native_gemm_ms", "rgsafemath_wall_ms", "rgsafemath_gemm_ms"}
    for left, right in zip(host["runs"], wasm["runs"], strict=True):
        for key in left:
            if key in skip:
                continue
            if left[key] != right[key]:
                raise SystemExit(f"{key} host {left[key]} wasm {right[key]}")
        print(
            f"M={left['M_images']} N={left['N']} s={left['s']} "
            f"digest_L={left['digest_L']} digest_alpha={left['digest_alpha']} "
            f"native_rel_res={left['native_rel_res']} "
            f"rgsafemath_rel_res={left['rgsafemath_rel_res']}"
        )
    print("gpridge webassembly cpu matches the native cpu build of the same source")


COMMANDS = {
    "rustc-at-least": rustc_at_least,
    "sha256": sha256,
    "entries-agree": entries_agree,
    "extract-headers": extract_headers,
    "ffi-bits": ffi_bits,
    "capnp-match": capnp_match,
    "enzyme-match": enzyme_match,
    "mlir-rewrite": mlir_rewrite,
    "mlir-match": mlir_match,
    "gpridge-match": gpridge_match,
}


def main() -> None:
    """Dispatch one check named on the command line."""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        names = ", ".join(sorted(COMMANDS))
        raise SystemExit(f"usage: wasm_checks.py <{names}> [args...]")
    COMMANDS[sys.argv[1]](*sys.argv[2:])


if __name__ == "__main__":
    main()

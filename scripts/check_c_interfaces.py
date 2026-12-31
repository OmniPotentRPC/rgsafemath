#!/usr/bin/env python3
"""Compare the C library with the C headers and with the Fortran declarations.

A linker sees only names. A header or a Fortran interface with another type, another order of the
arguments or another structure still links, and then passes wrong values. This script reads the
sources, so it needs no build:

- every exported function has a declaration in a header, and the other way round,
- both have the same return type and the same names and types of the arguments, in the same order,
- structures have the same members, and constants the same values,
- every Fortran interface has the types of the C function that it binds.

Usage: check_c_interfaces.py [--missing]
With --missing it also lists the C functions without a Fortran declaration.
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADERS = ["rgsafemath.h", "rgsafemath_dlpack.h"]
# The library reads a tensor of DLPack, and never the structures that own one.
OWNERS_OF_TENSORS = {"DLPackVersion", "DLManagedTensor", "DLManagedTensorVersioned"}

# One spelling for each type. C and Rust names of integers and floats map to it.
C_TYPES = {
    "double": "f64",
    "float": "f32",
    "size_t": "usize",
    "int": "i32",
    "DLDeviceType": "i32",
    **{f"{'u' * u}int{bits}_t": f"{'iu'[u]}{bits}" for u in (0, 1) for bits in (8, 16, 32, 64)},
}
RUST_TYPES = {"c_char": "char", "c_void": "void", "()": "void", "SumDigits": "i64"}
FORTRAN_TYPES = {
    "real(c_double)": "f64",
    "real(c_float)": "f32",
    "integer(c_size_t)": "usize",
    "type(c_ptr)": "void*",
    **{f"integer(c_int{bits}_t)": f"i{bits}" for bits in (8, 16, 32, 64)},
}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def split(text: str) -> list[str]:
    """Parts of a list between commas that no bracket encloses."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        depth += (char in "([{<") - (char in ")]}>")
        if char == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return [part.strip() for part in [*parts, text[start:]] if part.strip()]


def rust_type(text: str) -> str:
    text = text.strip()
    if pointer := re.match(r"\*(const|mut)\s+(.*)", text, re.S):
        return ("const " if pointer[1] == "const" else "") + rust_type(pointer[2]) + "*"
    if array := re.fullmatch(r"\[(.+);\s*(\w+)\]", text, re.S):
        return f"{rust_type(array[1])}[{array[2]}]"
    name = text.split("::")[-1]
    return RUST_TYPES.get(name, name)


def c_type(text: str) -> str:
    words = re.sub(r"\*", " * ", text).split()
    const = "const " if "const" in words else ""
    base = next(word for word in words if word not in ("const", "struct", "*"))
    return const + C_TYPES.get(base, base) + "*" * words.count("*")


def c_variable(text: str) -> tuple[str, str]:
    """Name and type of a declaration such as `const double *x` or `uint64_t extent[3]`."""
    text = text.strip()
    name, array = re.search(r"(\w+)\s*(?:\[\s*(\w*)\s*\])?$", text).groups()
    kind = c_type(text[: text.rindex(name)])
    return name, kind if array is None else f"{kind}[{array}]"


def constants(pattern: str, text: str) -> dict[str, str]:
    return {
        name.removeprefix("RGSAFEMATH_"): value for name, value in re.findall(pattern, text, re.M)
    }


def rust_interface() -> tuple[dict, dict, dict]:
    capi = sorted((ROOT / "crates/rgsafemath-capi/src").rglob("*.rs"))
    core = sorted((ROOT / "crates/rgsafemath-core/src").rglob("*.rs"))
    functions, structs, values = {}, {}, {}
    for path in capi + core:
        text = re.sub(r"//[^\n]*", "", read(path))
        for name, body in re.findall(
            r"#\[repr\(C[^\]]*\)\][^{;]*?pub struct (\w+) \{(.*?)\n\}", text, re.S
        ):
            fields = [part.split(":", 1) for part in split(body)]
            structs[name] = [
                (re.sub(r"pub(\(\w+\))?\s+", "", n).strip(), rust_type(t)) for n, t in fields
            ]
        values = constants(r"^pub const (\w+): \w+ = (\d+);", text) | values
        if path in core:
            continue
        for name, args, result in re.findall(
            r"no_mangle\)\]\s*(?:#\[[^\]]*\]\s*)*pub\s+(?:unsafe\s+)?extern \"C\" fn (\w+)\s*"
            r"\((.*?)\)\s*(?:->\s*([^{]+?)\s*)?\{",
            text,
            re.S,
        ):
            pairs = [arg.split(":", 1) for arg in split(args)]
            functions[name] = (
                rust_type(result or "()"),
                [(n.strip(), rust_type(t)) for n, t in pairs],
            )
    return functions, structs, values


def c_interface() -> tuple[dict, dict, dict]:
    functions, structs, values = {}, {}, {}
    for header in HEADERS:
        text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", read(ROOT / "include" / header), flags=re.S)
        values |= constants(r"^#define (\w+)[ ]+(\d+)[ ]*$", text)
        text = re.sub(r"^\s*#(?:[^\n]*\\\n)*[^\n]*", "", text, flags=re.M)
        for body, name in re.findall(r"typedef struct\s*\w*\s*\{(.*?)\}\s*(\w+)\s*;", text, re.S):
            if name in OWNERS_OF_TENSORS:
                continue
            fields = [c_variable(part) for part in body.split(";") if part.strip()]
            structs[name] = [(n, t.replace("[RGSAFEMATH_", "[")) for n, t in fields]
        for part in re.split(r"[;{}]", text):
            found = re.fullmatch(r"\s*([\w\s*]+?)(rgsafemath_\w+)\s*\(([^()]*)\)\s*", part)
            if found and not re.search(r"\b(static|return)\b", found[1]):
                args = [] if found[3].strip() == "void" else split(found[3])
                functions[found[2]] = c_type(found[1]), [c_variable(arg) for arg in args]
    return functions, structs, values


def fortran_interface() -> tuple[dict, dict]:
    text = re.sub(r"![^\n]*", "", read(ROOT / "fortran/src/rgsafemath_ffi.f90"))
    text = re.sub(r"&\s*\n\s*&?", " ", text).lower()
    functions, structs = {}, {}

    def variables(body: str) -> dict[str, str]:
        found = {}
        for left, right in re.findall(r"^\s*([^\n:]+(?:\([^)]*\))?[^\n:]*)::([^\n]*)$", body, re.M):
            kind, *attributes = [part.replace(" ", "") for part in split(left)]
            kind = FORTRAN_TYPES.get(kind) or re.fullmatch(r"type\((\w+)\)", kind)[1]
            if "value" not in attributes:
                kind += "*"
            if "intent(in)" in attributes and "value" not in attributes:
                kind = "const " + kind
            for name in split(right):
                found[re.match(r"\w+", name)[0]] = kind
        return found

    for name, body in re.findall(
        r"type, bind\(c\), public :: (\w+)\n(.*?)\n\s*end type", text, re.S
    ):
        structs[name] = [(n, t.rstrip("*")) for n, t in variables(body).items()]
    for args, name, result, body in re.findall(
        r"(?:function|subroutine)\s+\w+\s*\(([^)]*)\)\s*bind\(c,\s*name=\"(\w+)\"\)"
        r"\s*(?:result\((\w+)\))?(.*?)\n\s*end\s+(?:function|subroutine)",
        text,
        re.S,
    ):
        kinds = variables(re.sub(r"^\s*import.*$", "", body, flags=re.M))
        functions[name] = (
            kinds[result].rstrip("*") if result else "void",
            [kinds[arg] for arg in split(args)],
        )
    return functions, structs


def same_in_fortran(fortran: str, c: str) -> bool:
    """Fortran has no unsigned integers, and `type(c_ptr)` stands for every pointer."""
    c = re.sub(r"\bu(\d+)", r"i\1", re.sub(r"\[\w*\]", "*", c))
    return fortran == c or (fortran == "void*" and c.endswith("*"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--missing", action="store_true")
    options = parser.parse_args()
    rust, rust_structs, rust_constants = rust_interface()
    c, c_structs, c_constants = c_interface()
    fortran, fortran_structs = fortran_interface()
    errors = []

    for name in sorted(rust.keys() - c.keys()):
        errors.append(f"{name}: no header declares it")
    for name in sorted(c.keys() - rust.keys()):
        errors.append(f"{name}: the library does not export it")
    both = sorted(rust.keys() & c.keys())

    # Structures have other names in Rust. The functions show which ones belong together.
    renamed = {}
    for name in both:
        kinds = [(rust[name][0], c[name][0])]
        kinds += [(old, new) for (_, old), (_, new) in zip(rust[name][1], c[name][1], strict=False)]
        for old, new in kinds:
            old, new = (re.sub(r"const |\*", "", kind) for kind in (old, new))
            if new.startswith("rgsafemath_"):
                renamed.setdefault(old, new)

    def in_c(variables: list[tuple[str, str]]) -> list[tuple[str, str]]:
        return [
            (name, re.sub(r"\w+", lambda word: renamed.get(word[0], word[0]), kind))
            for name, kind in variables
        ]

    for name in both:
        library = in_c([("result", rust[name][0]), *rust[name][1]])
        header = [("result", c[name][0]), *c[name][1]]
        if library != header:
            errors.append(f"{name}: the library has {library}, the header {header}")
    rust_names = {new: old for old, new in renamed.items()}
    for name, header in c_structs.items():
        library = rust_structs.get(rust_names.get(name, name))
        if library is None or in_c(library) != header:
            errors.append(f"{name}: the library has {library}, the header {header}")
    shared = rust_constants.keys() & c_constants.keys()
    for name in sorted(shared):
        if rust_constants[name] != c_constants[name]:
            errors.append(
                f"{name}: {rust_constants[name]} in the library, {c_constants[name]} in the header"
            )

    for name in sorted(fortran):
        if name not in c:
            errors.append(f"{name}: a Fortran interface binds it, and no header declares it")
            continue
        kinds = [fortran[name][0], *fortran[name][1]]
        header = [c[name][0], *(kind for _, kind in c[name][1])]
        if len(kinds) != len(header) or not all(map(same_in_fortran, kinds, header)):
            errors.append(f"{name}: Fortran has {kinds}, the header {header}")
    for name, fields in fortran_structs.items():
        header = c_structs.get(name, [])
        if [n for n, _ in fields] != [n for n, _ in header] or not all(
            same_in_fortran(kind, other)
            for (_, kind), (_, other) in zip(fields, header, strict=True)
        ):
            errors.append(f"{name}: Fortran has {fields}, the header {header}")

    if options.missing:
        print("C functions without a Fortran declaration:")
        print("\n".join(f"  {name}" for name in c if name not in fortran))
    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"{len(c)} functions, {len(c_structs)} structures and {len(shared)} constants of the C "
        f"headers and {len(fortran)} Fortran interfaces agree with the library"
    )


if __name__ == "__main__":
    main()

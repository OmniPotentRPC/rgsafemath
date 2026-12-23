#!/usr/bin/env python3
"""Turn Enzyme forward rules back into struct returns.

clang's wasm32 ABI lowers a {double, double} return to an sret pointer.
Enzyme 0.0.320 then extracts field 1 of a value return and aborts on the
sret form. Rewrite only those forward rules, before the Enzyme pass.
"""

import re
import sys

SRET = (
    r"ptr dead_on_unwind noalias nocapture writable writeonly "
    r"sret\(%struct\.rgsafemath_enzyme_fwd_f64_t\) align 8 %0, "
)
DEFINE = re.compile(
    r"^define internal void (@\S+)\(" + SRET,
    re.M,
)
TOKEN0 = re.compile(r"(?<![\w.%])%0(?!\d)")


def rewrite(text):
    matches = list(DEFINE.finditer(text))
    if not matches:
        raise SystemExit("no wasm sret Enzyme forward rules to rewrite")
    out = []
    cursor = 0
    for match in matches:
        out.append(text[cursor:match.start()])
        name = match.group(1)
        body_start = text.find("{", match.end())
        if body_start < 0:
            raise SystemExit(f"no body for {name}")
        # The next function starts at the following "define " at column 0.
        nxt = text.find("\ndefine ", body_start)
        end = nxt if nxt >= 0 else len(text)
        header_rest = text[match.end():body_start]
        body = text[body_start:end]
        body = TOKEN0.sub("%enzsret", body)
        if "ret void" not in body:
            raise SystemExit(f"{name} has no ret void after the sret rewrite")
        body = body.replace(
            "ret void",
            "%enzret = load %struct.rgsafemath_enzyme_fwd_f64_t, ptr %enzsret, align 8\n"
            "  ret %struct.rgsafemath_enzyme_fwd_f64_t %enzret",
            1,
        )
        # A second ret void would be a second return we did not rewrite.
        if "ret void" in body:
            raise SystemExit(f"{name} has more than one return")
        insert = (
            "{\n  %enzsret = alloca %struct.rgsafemath_enzyme_fwd_f64_t, align 8"
        )
        if not body.startswith("{"):
            raise SystemExit(f"{name} body does not start at the brace")
        body = insert + body[1:]
        out.append(
            f"define internal %struct.rgsafemath_enzyme_fwd_f64_t {name}("
            + header_rest
            + body
        )
        cursor = end
    out.append(text[cursor:])
    rewritten = "".join(out)
    if SRET.strip() and "sret(%struct.rgsafemath_enzyme_fwd_f64_t)" in rewritten:
        raise SystemExit("an sret forward rule was left in place")
    return rewritten, len(matches)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src, encoding="utf-8").read()
    rewritten, count = rewrite(text)
    open(dst, "w", encoding="utf-8").write(rewritten)
    print(f"rewrote {count} Enzyme forward rules")


if __name__ == "__main__":
    main()

"""Print the long dot2 programs the Chrome page submits."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_PROG = Path(__file__).resolve().parents[1] / "python" / "rgsafemath" / "webgpu_prog.py"


def _program_dot2():
    """Load the program builder without importing the native extension."""
    spec = importlib.util.spec_from_file_location("webgpu_prog", _PROG)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {_PROG}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.program_dot2


def main() -> None:
    """Write one JSON list of ``(entry, words, hex, label)`` cases."""
    program_dot2 = _program_dot2()
    cases: list[list[object]] = []
    for length, hexbits in ((5316, "40b4c40000000000"), (5318, "40b4c60000000000")):
        ones = [1.0] * length
        cases.append(["dot2", program_dot2(ones, ones), hexbits, f"dot2 n={length}"])
    print(json.dumps(cases))


if __name__ == "__main__":
    main()

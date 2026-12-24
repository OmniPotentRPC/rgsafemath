"""Print the long sixteen-lane dot2 payloads the Chrome page submits."""

from __future__ import annotations

import json
import struct


def lane_words(length: int) -> list[int]:
    """n, then x, then y, packed the way ``dot2_lanes`` reads u32 pairs."""
    raw = bytearray((1 + length * 2) * 8)
    struct.pack_into("<I", raw, 0, length)
    one = struct.pack("<d", 1.0)
    for index in range(length):
        start = 8 + index * 8
        raw[start : start + 8] = one
        partner = 8 + (length + index) * 8
        raw[partner : partner + 8] = one
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def main() -> None:
    """Write one JSON list of ``(entry, words, hex, label)`` cases."""
    cases: list[list[object]] = []
    for length, hexbits in ((5316, "40b4c40000000000"), (5318, "40b4c60000000000")):
        cases.append(["dot2_lanes", lane_words(length), hexbits, f"dot2 n={length}"])
    print(json.dumps(cases))


if __name__ == "__main__":
    main()

"""Print the long sixteen-lane dot2 payloads the Chrome page submits.

Ones, mixed, and cancellation cases use the ``dot2_lanes`` layout:
one ``u32`` length, padding, then ``x`` and ``y`` as binary64.
"""

from __future__ import annotations

import json
import struct


def lane_words(xs: list[float], ys: list[float]) -> list[int]:
    """Pack ``n``, then ``x``, then ``y``, the way ``dot2_lanes`` reads u32 pairs."""
    words = [len(xs), 0]
    for value in xs + ys:
        bits = struct.unpack("<Q", struct.pack("<d", float(value)))[0]
        words.append(bits & 0xFFFFFFFF)
        words.append(bits >> 32)
    return words


def tile(
    length: int, pattern: tuple[float, ...], weights: tuple[float, ...]
) -> tuple[list[float], list[float]]:
    """Repeat two patterns. The result is not a vector of ones."""
    return (
        [pattern[index % len(pattern)] for index in range(length)],
        [weights[index % len(weights)] for index in range(length)],
    )


def main() -> None:
    """Write one JSON list of ``(entry, words, hex, label)`` cases."""
    cases: list[list[object]] = []
    for length, hexbits in ((5316, "40b4c40000000000"), (5318, "40b4c60000000000")):
        ones = [1.0] * length
        cases.append(["dot2_lanes", lane_words(ones, ones), hexbits, f"dot2 n={length}"])
    mixed_x, mixed_y = tile(5316, (1.0e16, 1.0, -1.0e16, 0.25), (1.0, -2.0, 0.5))
    cases.append(
        ["dot2_lanes", lane_words(mixed_x, mixed_y), "c0714e0000000000", "dot2 mixed n=5316"]
    )
    cancel_x, cancel_y = tile(5316, (1.0e16, 1.0, -1.0e16, 0.1), (1.0, -1.0, 1.0e-16))
    cases.append(
        ["dot2_lanes", lane_words(cancel_x, cancel_y), "3d2b8170ef54646d", "dot2 cancel n=5316"]
    )
    print(json.dumps(cases))


if __name__ == "__main__":
    main()

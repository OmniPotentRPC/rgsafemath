import math
import random
import struct
import pytest
from rgsafemath import OrderedF64


def to_bits(x):
    return int.from_bytes(struct.pack("<d", x), "little")


def as_float(x):
    return struct.unpack("<d", x.to_bytes(8, "little"))[0]


def canonical_tree(values, op):
    if len(values) == 1:
        return values[0]
    mid = 1 << ((len(values)-1).bit_length()-1)
    a, b = canonical_tree(values[:mid], op), canonical_tree(values[mid:], op)
    if op == "sum":
        return a+b
    if op == "product":
        return a*b
    return a-b


@pytest.mark.parametrize("op", ["sum", "product", "difference"])
def test_different_input_and_merge_orders(op):
    r = random.Random(20261217)
    for n in [1, 2, 3, 5, 16, 31, 37, 63, 128, 1025]:
        bits = [r.getrandbits(64) for i in range(n)]
        expect = canonical_tree(list(map(as_float, bits)), op)
        want = to_bits(expect) if not math.isnan(expect) else 0x7FF8000000000000
        direct = OrderedF64(8, n, op)
        for i in range(n):
            direct.push_bits(i, bits[i])
        assert direct.finish_bits() == want
        canonical = direct.to_wire()
        assert direct.block_count() == n.bit_count()
        for _ in range(20):
            idx = list(range(n))
            r.shuffle(idx)
            states = [OrderedF64(8, n, op) for _ in range(7)]
            for i in idx:
                r.choice(states).push_bits(i, bits[i])
            while len(states) > 1:
                r.shuffle(states)
                a = states.pop()
                b = OrderedF64.from_wire(states.pop().to_wire())
                a.merge(b)
                states.append(a)
            assert states[0].finish_bits() == want
            assert states[0].to_wire() == canonical


def test_diagnostics_and_protocol():
    s = OrderedF64(42, 4)
    for i, v in [(3, 1.), (0, 1e16), (2, -1e16), (1, 1.)]:
        s.push(i, v)
    assert s.finish() == 0.
    with pytest.raises(ValueError, match="overlap"):
        s.push(0, 1.)
    with pytest.raises(ValueError, match="missing"):
        OrderedF64(42, 4).finish()
    with pytest.raises(ValueError, match="different"):
        s.merge(OrderedF64(43, 4))
    with pytest.raises(ValueError, match="out of range"):
        s.push(4, 1.)
    wire = s.to_wire()
    broken = [wire+b"\0", wire[:-1], b"RGO2"+wire[4:], wire[:5]+b"\1"+wire[6:]]
    for b in broken:
        with pytest.raises(ValueError, match="RGO1"):
            OrderedF64.from_wire(b)
    assert OrderedF64.from_wire(wire).finish_bits() == 0


def test_misaligned_bulk_spans_are_identical_and_atomic():
    import numpy as np
    n = 4093
    direct = OrderedF64(88, n)
    data = np.ascontiguousarray(np.random.default_rng(13).normal(size=n)).view(np.uint64)
    direct.push_span_bits(0, data)
    indices = [0, 13, 2047, 2077, n]
    spans = list(zip(indices, indices[1:]))
    reused = OrderedF64(88, n)
    for a,b in reversed(spans):
        reused.push_span_bits(a, data[a:b])
    assert direct.to_wire() == reused.to_wire()
    check = OrderedF64(88, n)
    check.push_span_bits(17, data[17:37])
    before = check.to_wire()
    with pytest.raises(ValueError, match="overlap"):
        check.push_span_bits(0, data[:18])
    assert check.to_wire() == before
    with pytest.raises(ValueError, match="contiguous"):
        check.push_span_bits(0, data[::2])

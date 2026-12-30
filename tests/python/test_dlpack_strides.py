"""DLPack reductions honor element strides and byte_offset."""

from __future__ import annotations

import numpy as np
import pytest

import rgsafemath as sm


def test_stride_two_skips_the_gaps() -> None:
    base = np.array([1.0e16, 999.0, 1.0, 999.0, -1.0e16], dtype=np.float64)
    view = base[::2]
    assert view.strides[0] == 16
    assert sm.dlpack_sum2(view) == 1.0
    assert sm.dlpack_repro_sum(view) == 1.0
    assert sm.dlpack_sum2(view) != 1999.0


def test_negative_stride_and_byte_offset() -> None:
    base = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    reversed_view = base[::-1]
    assert reversed_view.strides[0] < 0
    assert sm.dlpack_repro_sum(reversed_view) == 15.0
    assert sm.dlpack_sum2(reversed_view) == 15.0
    offset = base[1::2]
    assert sm.dlpack_repro_sum(offset) == 10.0
    column = np.array([[1.0e16, 999.0], [1.0, 999.0], [-1.0e16, 999.0]], dtype=np.float64)
    assert sm.dlpack_sum2(column[:, 0]) == 1.0


def test_strided_dot_uses_logical_pairs() -> None:
    left = np.array([1.0e16, 7.0, 1.0, 9.0, -1.0e16], dtype=np.float64)[::2]
    right = np.array([1.0, 7.0, 3.0, 9.0, 1.0], dtype=np.float64)[::2]
    # Logical pairs are (1e16, 1), (1, 3), (-1e16, 1). The certified dot is 3.
    assert sm.dlpack_dot2(left, right) == 3.0
    assert sm.dlpack_repro_dot(left, right) == 3.0
    flipped = np.array([3.0, 1.0, 2.0], dtype=np.float64)[::-1]
    weights = np.array([4.0, 5.0, 6.0], dtype=np.float64)
    assert sm.dlpack_dot2(flipped, weights) == 2.0 * 4.0 + 1.0 * 5.0 + 3.0 * 6.0
    dense = np.array([1.0, 3.0, 1.0], dtype=np.float64)
    assert sm.dlpack_repro_dot(left, dense) == 3.0


def _same_order_negative(values: np.ndarray) -> np.ndarray:
    """Negative stride whose logical order is `values`, with a gap between elements."""
    n = int(values.shape[0])
    stored = np.zeros(n * 2, dtype=values.dtype)
    for index, value in enumerate(values):
        stored[(n - 1 - index) * 2] = value
    view = stored[(n - 1) * 2 :: -2]
    assert view.shape == (n,)
    assert view.strides[0] < 0
    assert np.array_equal(view, values)
    return view


def test_strided_float64_matches_the_contiguous_accumulator() -> None:
    # Two stride-2 pairs (2^-1022, 2^-53). The exact product sum is 2^-1074.
    left = np.array([2.0**-1022, 0.0, 2.0**-1022], dtype=np.float64)[::2]
    right = np.array([2.0**-53, 0.0, 2.0**-53], dtype=np.float64)[::2]
    assert left.strides[0] == 16
    dense_left = np.ascontiguousarray(left)
    dense_right = np.ascontiguousarray(right)
    got = sm.dlpack_repro_dot(left, right)
    ref = sm.repro_dot(dense_left, dense_right)
    assert got.hex() == ref.hex() == (2.0**-1074).hex()
    neg_left = _same_order_negative(dense_left)
    neg_right = _same_order_negative(dense_right)
    assert sm.dlpack_repro_dot(neg_left, neg_right).hex() == ref.hex()

    # Length 9. The lane tree and a sequential Sum2::add disagree by one ulp.
    words = (
        "0x1.0000000000000p+53",
        "0x1.0000000000000p+0",
        "-0x1.0000000000000p+53",
        "-0x1.3e02890dd6caep-2",
        "-0x1.50b736a849b82p-2",
        "-0x1.9594426fcc473p-1",
        "0x1.d1e087541f731p-2",
        "-0x1.9650b23f3fe39p-4",
        "0x1.17301512b660bp-1",
    )
    logical = np.array([float.fromhex(word) for word in words], dtype=np.float64)
    gap = np.zeros(logical.size * 2, dtype=np.float64)
    gap[::2] = logical
    view = gap[::2]
    assert view.shape == (9,) and view.strides[0] == 16
    dense = np.ascontiguousarray(view)
    contiguous = sm.sum2(dense)
    assert contiguous.hex() == "0x1.e0ca4054032a3p-2"
    assert sm.dlpack_sum2(view).hex() == contiguous.hex()
    assert sm.dlpack_sum2(_same_order_negative(dense)).hex() == contiguous.hex()


def test_strided_float16() -> None:
    base = np.array([1.0, 9.0, 2.0, 9.0, 3.0], dtype=np.float16)
    assert sm.dlpack_sum2(base[::2]) == 6.0
    assert sm.dlpack_repro_sum(base[::-1]) == 24.0


def _offset_view(base: np.ndarray):
    """DLPack producer whose logical element 0 is one float64 past `base`."""
    import ctypes

    shape = (ctypes.c_int64 * 1)(3)
    strides = (ctypes.c_int64 * 1)(1)

    class DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]

    class DLDataType(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_uint8),
            ("bits", ctypes.c_uint8),
            ("lanes", ctypes.c_uint16),
        ]

    class DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", DLDevice),
            ("ndim", ctypes.c_int),
            ("dtype", DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class DLManagedTensor(ctypes.Structure):
        _fields_ = [
            ("dl_tensor", DLTensor),
            ("manager_ctx", ctypes.c_void_p),
            ("deleter", ctypes.c_void_p),
        ]

    managed = DLManagedTensor()
    managed.dl_tensor.data = base.ctypes.data
    managed.dl_tensor.device.device_type = 1
    managed.dl_tensor.ndim = 1
    managed.dl_tensor.dtype.code = 2
    managed.dl_tensor.dtype.bits = 64
    managed.dl_tensor.dtype.lanes = 1
    managed.dl_tensor.shape = shape
    managed.dl_tensor.strides = strides
    managed.dl_tensor.byte_offset = 8
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    new_capsule.restype = ctypes.py_object

    class _Offset:
        def __dlpack__(self, *_args, **_kwargs):
            return new_capsule(ctypes.addressof(managed), b"dltensor", None)

    _Offset._keep = (base, shape, strides, managed)
    return _Offset()


def test_byte_offset_selects_the_logical_origin() -> None:
    base = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    # Origin is the second element. Ignoring byte_offset would sum 10+20+30.
    assert sm.dlpack_sum2(_offset_view(base)) == 90.0
    assert sm.dlpack_repro_sum(_offset_view(base)) == 90.0
def test_a_row_reduction_reads_the_tensor_in_place() -> None:
    torch = pytest.importorskip("torch")
    from rgsafemath import torch_ops

    rows = torch.tensor([[1.0e16, 1.0, -1.0e16], [1.0, 2.0, 4.0]], dtype=torch.float64)
    matrix = torch_ops._cpu_matrix(rows)
    assert np.shares_memory(matrix, rows.numpy())
    assert torch_ops.sum2_dim_op(rows, -1, False).tolist() == [1.0, 7.0]
    # A cube keeps its leading axes together, and a transpose is packed first.
    assert torch_ops._cpu_matrix(rows.reshape(1, 2, 3)).shape == (2, 3)
    assert torch_ops.sum2_dim_op(rows.T, 0, False).tolist() == [1.0, 7.0]
    assert torch_ops._cpu_matrix(torch.zeros(3, 0, dtype=torch.float64)).shape == (3, 0)
    assert torch_ops.sum2_dim_op(rows[:, :0], 1, False).tolist() == [0.0, 0.0]

# MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

"""Tensors that other packages lend through DLPack."""

import ctypes
import gc
import math
import weakref

import numpy as np
import pytest

import rgsafemath as sm

NUMBERS = np.array([1e10, 1.0, -1e10, 2.5])
SUMS = [sm.dlpack_sum2, sm.dlpack_repro_sum]
DOTS = [sm.dlpack_dot2, sm.dlpack_repro_dot]


class Tensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


DELETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class Plain(ctypes.Structure):
    _fields_ = [("tensor", Tensor), ("context", ctypes.c_void_p), ("deleter", DELETER)]


class Versioned(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("context", ctypes.c_void_p),
        ("deleter", DELETER),
        ("flags", ctypes.c_uint64),
        ("tensor", Tensor),
    ]


class Owner:
    """The owner of a tensor of the numbers 1, 2, 3, 4, 5, 6 with any fields that a test needs."""

    def __init__(self, shape=(2, 3), strides=None, version=None, **fields):
        self.numbers = (ctypes.c_double * 6)(1, 2, 3, 4, 5, 6)
        lengths = ctypes.c_int64 * len(shape)
        self.tensor = Tensor(
            data=ctypes.addressof(self.numbers),
            device_type=1,
            ndim=len(shape),
            code=2,
            bits=64,
            lanes=1,
            shape=lengths(*shape),
            strides=None if strides is None else lengths(*strides),
        )
        for name, value in fields.items():
            setattr(self.tensor, name, value)
        self.returned = 0
        self.deleter = DELETER(self.take_back)
        if version is None:
            self.managed, self.name = Plain(self.tensor, None, self.deleter), b"dltensor"
        else:
            self.managed = Versioned(*version, None, self.deleter, 1, self.tensor)
            self.name = b"dltensor_versioned"

    def take_back(self, _address):
        self.returned += 1

    def __dlpack__(self, max_version=None):
        new = ctypes.pythonapi.PyCapsule_New
        new.restype, new.argtypes = (
            ctypes.py_object,
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p],
        )
        return new(ctypes.addressof(self.managed), self.name, None)


@pytest.mark.parametrize("version", [None, (1, 0), (1, 9)])
@pytest.mark.parametrize(
    ("fields", "total"),
    [
        ({}, 21.0),
        ({"strides": (3, 1)}, 21.0),
        ({"shape": (1, 6, 1), "strides": (99, 1, -7)}, 21.0),
        ({"shape": (), "byte_offset": 16}, 3.0),
        ({"shape": (4,), "byte_offset": 16}, 18.0),
        ({"shape": (5, 0), "data": None}, 0.0),
        ({"strides": (1, 2)}, 21.0),
        ({"strides": (3, -1), "byte_offset": 16}, 21.0),
        ({"strides": (0, -2), "byte_offset": 32}, 18.0),
        ({"shape": (2, 1, 2), "strides": (4, -(2**63), 1)}, 14.0),
    ],
)
def test_a_tensor_is_read_once_and_given_back(version, fields, total):
    owner = Owner(version=version, **fields)
    for returned, reduce in enumerate(SUMS, start=1):
        assert reduce(owner) == total
        assert owner.returned == returned


@pytest.mark.parametrize("version", [None, (1, 0), (2, 0)])
@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"device_type": 2}, "tensor must be in the memory of the CPU"),
        ({"lanes": 2}, "tensor must have the dtype"),
        ({"code": 0}, "tensor must have the dtype"),
        ({"bits": 128}, "tensor must have the dtype"),
        ({"byte_offset": 4}, "the elements of tensor are not aligned"),
        ({"data": None}, "the elements of tensor are not aligned"),
        ({"strides": (2**62, 1)}, "stride span overflow"),
        ({"strides": (3, -(2**63))}, "stride span overflow"),
        ({"shape": (2, -3)}, "tensor has a shape that is negative or too large"),
        ({"shape": (2**62, 2)}, "tensor has a shape that is negative or too large"),
        ({"shape": (2**40, 2**40)}, "tensor has a shape that is negative or too large"),
        ({"ndim": -1}, "tensor has a negative number of axes"),
        ({"shape": (6,), "strides": None, "ndim": 1, "bits": 0}, "tensor must have the dtype"),
    ],
)
def test_a_tensor_that_is_refused_is_given_back(version, fields, message):
    owner = Owner(version=version, **fields)
    if version == (2, 0):
        message = "tensor uses the version 2 of DLPack"
    for returned, reduce in enumerate(SUMS, start=1):
        with pytest.raises(ValueError, match=message):
            reduce(owner)
        assert owner.returned == returned
    for returned, reduce in enumerate(DOTS, start=3):
        with pytest.raises(ValueError, match=message.replace("tensor", "y", 1)):
            reduce(NUMBERS, owner)
        assert owner.returned == returned


def test_an_older_package_does_not_know_the_argument():
    class Old:
        def __dlpack__(self):
            return NUMBERS.__dlpack__()

    assert sm.dlpack_sum2(Old()) == 2.5 + 1.0


def test_what_has_no_tensor_is_refused():
    class Broken:
        def __init__(self, answer):
            self.answer = answer

        def __dlpack__(self, **options):
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

    used = NUMBERS.__dlpack__()
    np.from_dlpack(Broken(used))
    for wrong, error, message in [
        ([1.0, 2.0], ValueError, "tensor has no method __dlpack__"),
        (Broken(used), ValueError, "tensor.__dlpack__.. returns no tensor"),
        (Broken(None), ValueError, "tensor.__dlpack__.. returns no tensor"),
        (Broken(BufferError("not today")), BufferError, "not today"),
        (Broken(TypeError("no tensor")), TypeError, "no tensor"),
    ]:
        with pytest.raises(error, match=message):
            sm.dlpack_sum2(wrong)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
def test_the_bits_are_those_of_the_functions_for_arrays(dtype):
    x, y = np.random.default_rng(5).standard_normal((2, 40, 50)).astype(dtype)
    assert sm.dlpack_repro_sum(x) == sm.repro_sum(x)
    assert sm.dlpack_repro_dot(x, y) == sm.repro_dot(x, y)
    if dtype == np.float64:
        assert sm.dlpack_sum2(x) == sm.sum2(x)
        assert sm.dlpack_dot2(x, y) == sm.dot2(x, y)
    if dtype == np.float16:
        assert sm.dlpack_sum2(x) == sm.sum_f16(x)
        assert sm.dlpack_dot2(x, y) == sm.dot_f16(x, y)


@pytest.mark.parametrize("step", [1, -3])
def test_the_float32_sum_and_dot_stay_near_the_exact_value(step):
    rng = np.random.default_rng(7)
    x, y = np.ldexp(rng.standard_normal((2, 3000)), rng.integers(-20, 20, (2, 3000)))
    # The large terms cancel, so a plain sum in float64 is wrong.
    x = np.concatenate([x, -x[::-1], y[:9]]).astype(np.float32)
    y = np.concatenate([y, y[::-1], x[:9]]).astype(np.float32)
    x, y = (np.repeat(v, abs(step))[::step] for v in (x, y))
    products = x.astype(np.float64) * y
    for value, terms in (sm.dlpack_sum2(x), x), (sm.dlpack_dot2(x, y), products):
        values = np.asarray(terms, dtype=np.float64)
        exact, plain = math.fsum(values.tolist()), float(np.cumsum(values)[-1])
        # The bound of Ogita, Rump and Oishi (2005), Proposition 4.5: one rounding of the exact sum
        # and (n u)^2 times the sum of the magnitudes. These products are exact in float64.
        limit = 2.0**-53 * abs(exact) + (len(values) * 2.0**-53) ** 2 * float(np.abs(values).sum())
        errors = [abs(math.fsum([*values.tolist(), -result])) for result in (value, plain)]
        assert errors[0] <= limit < errors[1]


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
def test_a_strided_tensor_has_the_bits_of_its_copy(dtype):
    whole = np.random.default_rng(6).standard_normal((6, 10, 8)).astype(dtype)
    for x in (
        whole[:, :, ::2],
        whole[::-1, 1::3, ::-2],
        whole.transpose(2, 0, 1),
        whole[:, 3:4].T,
        np.broadcast_to(whole[0, 0], (3, 8)),
    ):
        copy = np.ascontiguousarray(x)
        for total in SUMS:
            assert total(x) == total(copy)
        for dot in DOTS:
            assert dot(x, x) == dot(x, copy) == dot(copy, x) == dot(copy, copy)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
def test_a_tensor_that_is_too_large_to_copy_raises(dtype):
    x = np.broadcast_to(np.ones(1, dtype), (1 << 57,))
    for call in (lambda: sm.dlpack_sum2(x), lambda: sm.dlpack_repro_dot(x, x)):
        with pytest.raises(MemoryError, match="strided tensor"):
            call()


def test_a_read_only_array_is_read():
    x = NUMBERS.copy()
    x.flags.writeable = False
    assert sm.dlpack_repro_sum(x) == 3.5
    assert sm.dlpack_repro_dot(x, x) == sm.repro_dot(x, x)


def test_two_tensors_must_agree():
    for reduce in DOTS:
        with pytest.raises(ValueError, match="^x and y must have the same dtype$"):
            reduce(NUMBERS, NUMBERS.astype(np.float32))
        with pytest.raises(ValueError, match="same number of elements, got 4 and 3"):
            reduce(NUMBERS, NUMBERS[1:])


def test_no_array_stays_alive():
    for call in (
        lambda array: sm.dlpack_sum2(array),
        lambda array: sm.dlpack_repro_dot(array, array),
        lambda array: pytest.raises(ValueError, sm.dlpack_dot2, array, array[:-1]),
        lambda array: sm.dlpack_sum2(array[::2]),
        lambda array: pytest.raises(ValueError, sm.dlpack_sum2, array.astype(int)),
    ):
        array = NUMBERS.copy()
        call(array)
        alive = weakref.ref(array)
        del array
        gc.collect()
        assert alive() is None

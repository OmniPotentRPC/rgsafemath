# MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

"""Arrays of every kind as arguments, and as `out`, for each function that reads arrays."""

import ast
import inspect
import re
import struct
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import rgsafemath as sm

RNG = np.random.default_rng(11)
XS, YS = RNG.uniform(0.1, 0.9, (2, 3, 4))
LEFT, RIGHT, TARGET = (RNG.standard_normal(shape) for shape in [(3, 4), (4, 5), (3, 5)])
INTEGERS = RNG.integers(-(2**62), 2**62, (2, 3, 3))


def bfloat16_bits(numbers):
    return (numbers.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def positive_definite(n):
    factor = RNG.standard_normal((n, n))
    square = factor @ factor.T + n * np.eye(n)
    return (square + square.T) / 2


def eigenpairs(a, b, count):
    """Approximate solutions of `a @ x = lam * b @ x`."""
    inverse = np.linalg.inv(np.linalg.cholesky(b))
    lam, y = np.linalg.eigh(inverse @ a @ inverse.T)
    return (inverse.T @ y)[:, :count], lam[:count]


A, B, COVARIANCE = (positive_definite(6) for _ in range(3))
X, LAM = eigenpairs(A, B, 6)
BLOCK, SCALE = positive_definite(3), np.array([0.5, 1.0, 2.0])
BLOCK_FACTOR = np.linalg.cholesky(SCALE[:, None] * BLOCK * SCALE)
BLOCK_PAIRS = eigenpairs(A, np.kron(np.eye(2), BLOCK), 2)
RIGHT_SIDES = RNG.standard_normal((6, 3))
SOLUTIONS = np.linalg.solve(COVARIANCE, RIGHT_SIDES)
NOISE, PRIOR = np.full(6, 0.5), np.full(2, 100.0)
SPARSE = np.array([0, 2, 3, 5]), np.array([0, 3, 1, 2, 3]), RNG.standard_normal(5)
WORDS = np.array([sm.binary128_from_f64(x) for x in LEFT.flat], dtype=np.uint64)
WORDS_A = WORDS[:6].reshape(2, 3, 2).copy()
WORDS_B = WORDS[6:12].reshape(3, 2, 2).copy()
GSVD_C = np.array([0.6, 0.8, 0.5])
GSVD_S = np.sqrt(1.0 - GSVD_C**2)
GSVD_A, GSVD_B = np.diag(GSVD_C), np.diag(GSVD_S)
GTH_N = np.array([[0.0, 0.3, 0.1], [0.2, 0.0, 0.2], [0.1, 0.2, 0.0]])
GTH_U = np.array([1.0, 2.0, 1.5])
GTH_V = np.array([0.5, 0.25, 0.4])
GTH_W = np.array([[0.0, 0.5, 0.5], [0.25, 0.0, 0.75], [0.4, 0.6, 0.0]])
GTH_COND = np.array([[0.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 2.0, 0.0]])

# The arguments of one valid call for each function to which an array is a sequence of numbers.
SEQUENCES = {
    **{name: (XS,) for name in sm.__all__ if name.endswith(("_slice", "_slice_parallel"))},
    "atan2_certified_slice": (YS, XS),
    "atan2_certified_slice_parallel": (YS, XS),
    "erfcx_deriv_slice": (XS, YS),
    "log1mexp_slice": (-XS,),
    "sum2": (LEFT,),
    "sum2_rows": (LEFT,),
    "mean2": (LEFT,),
    "mean2_by": (LEFT, 4.0),
    "mean2_rows": (LEFT,),
    "sum_k": (LEFT, 4),
    "exact_sum": (LEFT,),
    "repro_sum": (LEFT,),
    "fast_acc_sum": (LEFT,),
    "exact_sum_sign": (LEFT,),
    "fab_sum": (LEFT, 5),
    "one_minus_sum": (LEFT,),
    "log_sum_exp_certified": (LEFT,),
    "log_sum_exp_rows": (LEFT,),
    "log_softmax_rows": (LEFT,),
    "blue_norm2": (LEFT,),
    "blue_norm2_tuned": (LEFT,),
    "blue_norm2_rows": (LEFT,),
    "welford_stats": (LEFT,),
    "weighted_welford_stats": (XS, YS),
    "entropy_bits_certified": (XS,),
    "pebay_cov_stats": (XS, YS),
    "lag1_autocorr_certified": (XS,),
    "brier_score_certified": (XS, YS),
    "log_loss_certified": (XS, YS),
    "flyvbjerg_petersen_certified_se": (XS,),
    "suffix_scatter_equilibration": (XS,),
    "l1_distance_certified": (XS, YS),
    "lp_norm_certified": (XS, 3.0),
    "lp_distance_certified": (XS, YS, 3.0),
    "schur_rank1_residual_certified": (20.0, XS[0].copy()),
    "comp_horner": (LEFT, 0.7),
    "comp_clenshaw": (LEFT, 0.7),
    "sum_f16": (XS.astype(np.float16),),
    "repro_sum_f16": (XS.astype(np.float16),),
    "sum_bf16": (bfloat16_bits(XS),),
    "repro_sum_bf16": (bfloat16_bits(XS),),
    "dot2": (XS, YS),
    "dot2_rows": (LEFT, LEFT.copy()),
    "dot2_tuned": (XS, YS),
    "dot2_tuned_floor": (XS, YS),
    "dot2_dekker": (XS, YS),
    "dot_k": (XS, YS, 4),
    "exact_dot": (XS, YS),
    "exact_dot3": (XS, YS, XS.copy()),
    "repro_dot": (XS, YS),
    "repro_dot_rows": (LEFT, LEFT.copy()),
    "repro_dot_rows_broadcast": (LEFT, LEFT[0].copy()),
    "ozaki2_dot": (XS, YS),
    "angle_rad": (XS, YS),
    "acute_angle_rad": (XS, YS),
    "dot_f16": (XS.astype(np.float16), YS.astype(np.float16)),
    "dot_bf16": (bfloat16_bits(XS), bfloat16_bits(YS)),
}
# And for each function that reads matrices. An array with one axis is a sequence here too.
MATRICES = {
    "gemv_dot2": (LEFT, RIGHT[:, 0].copy()),
    "gemm_dot2": (LEFT, RIGHT),
    "gemm_f16": (LEFT.astype(np.float16), RIGHT.astype(np.float16)),
    "gemm_bf16": (bfloat16_bits(LEFT), bfloat16_bits(RIGHT)),
    "gemm_exact_residual": (LEFT, RIGHT, TARGET),
    "exact_gemm": (LEFT, RIGHT),
    "ozaki2_gemm": (LEFT, RIGHT),
    "ozaki_fp8_e4m3_gemm": (LEFT, RIGHT),
    "ozaki_fp8_e5m2_gemm": (LEFT, RIGHT),
    "centered_crt_gemm_i64": tuple(INTEGERS),
    "gram_upper_u64": (bfloat16_bits(LEFT),),
    "gram_upper_f64_simd": (bfloat16_bits(LEFT),),
    "gram_upper_ozaki_ii": (bfloat16_bits(LEFT),),
    "csr_dot2_residual": (*SPARSE, RIGHT, TARGET),
    "goal_cert_gp_posterior": (COVARIANCE, RIGHT_SIDES, SOLUTIONS, NOISE, PRIOR),
    "goal_cert_unfinished_queries": (
        *(COVARIANCE, RIGHT_SIDES, SOLUTIONS, NOISE, PRIOR),
        *(1e-20, 1e-20),
    ),
    "goal_cert_pcg_refine": (
        *(COVARIANCE, NOISE, np.linalg.cholesky(COVARIANCE), RIGHT_SIDES, PRIOR),
        *(1e-9, 1e-9, 20),
    ),
    "subspace_angles_rad": (np.linalg.qr(RIGHT[:, :2])[0], np.linalg.qr(RIGHT[:, 2:])[0]),
    "cell_geometry_certified": (BLOCK,),
    "ruiz_equilibrate": (LEFT,),
    "mgs2_reorthogonalize": (RIGHT[:, :3].copy(),),
    "sym_gev_exact_residual": (A, B, X[:, :2].copy(), LAM[:2]),
    "sym_gev_exact_rayleigh": (A, B, X[:, 0].copy()),
    "sym_gev_b_orthonormalize": (B, X[:, :2].copy()),
    "sym_gev_subset_refine": (A, B, X[:, :2].copy(), LAM[:2]),
    "sym_gev_subset_refine_block2": (A, BLOCK, BLOCK_FACTOR, SCALE, *BLOCK_PAIRS),
    "sym_gev_subset_refine_compact_wy": (A, B, X[:, :2].copy(), LAM[:2]),
    "sym_gev_cluster_subspace_bound": (A, B, X[:, :2].copy(), LAM[:2], 1.0),
    "sym_matrix_exp_certified": (A,),
    "sym_matrix_sqrt_certified": (A,),
    "gsvd_certified_bounds": (
        GSVD_A,
        GSVD_B,
        np.eye(3),
        np.eye(3),
        np.eye(3),
        GSVD_C,
        GSVD_S,
    ),
    "gth_triplet_solve": (GTH_N, GTH_U, GTH_V, GTH_V.copy()),
    "gth_friedkin_johnsen_solve": (
        GTH_W,
        np.array([0.25, 0.5, 0.4]),
        np.array([1.0, -1.0, 0.5]),
    ),
    "gth_degroot_stationary": (GTH_W,),
    "gth_triplet_interval_certify": (
        GTH_N,
        GTH_N.copy(),
        GTH_U,
        GTH_V,
        GTH_V.copy(),
        GTH_V.copy(),
        GTH_V.copy(),
    ),
    "graph_laplacian_effective_resistance": (GTH_COND, 0, 2),
    "weiszfeld_geometric_median_certified": (LEFT, np.ones(3)),
    "ogita_aishima_sygev_refine": (A, B, X, LAM),
    "dpp_greedy_map_certified": (COVARIANCE, 3),
    "spd_factor_ozaki_adaptive": (COVARIANCE,),
    "spd_solve_refine": (COVARIANCE, RIGHT_SIDES),
    "solve_assignment": (np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]]),),
    "binary128_add": (WORDS, WORDS[::-1].copy()),
    "binary128_sum": (WORDS,),
    "binary128_dot": (WORDS, WORDS[::-1].copy()),
    "binary128_gemm_ozaki2": (WORDS_A, WORDS_B),
}
CALLS = SEQUENCES | MATRICES


def same(left, right):
    """Whether two results have the same types, shapes and bits."""
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[key], right[key]) for key in left)
    if isinstance(left, tuple):
        return len(left) == len(right) and all(map(same, left, right))
    if isinstance(left, np.ndarray):
        elements = np.ndarray.tolist if left.dtype == object else np.ndarray.tobytes
        return (left.dtype, left.shape, elements(left)) == (
            *(right.dtype, right.shape),
            elements(right),
        )
    if isinstance(left, float):
        return struct.pack("d", left) == struct.pack("d", right)
    return type(left) is type(right) and left == right


def call(name, changes=(), **options):
    """The result of `name` for its valid arguments, some of which `changes` replaces."""
    arguments = list(CALLS[name])
    for place, argument in changes:
        arguments[place] = argument
    return getattr(sm, name)(*arguments, **options)


def arrays(name):
    """The place, the name and the value of each array among the arguments of `name`."""
    parameters = inspect.signature(getattr(sm, name)).parameters
    return [
        (place, parameter, argument)
        for place, (parameter, argument) in enumerate(zip(parameters, CALLS[name], strict=False))
        if isinstance(argument, np.ndarray)
    ]


def about(parameter):
    """A message naming the argument, either at the start or in PyO3's note."""
    return rf"(?:^(?:argument ')?{parameter}\b|\bwhile processing '{parameter}'$)"


def test_the_tables_have_every_function_that_reads_arrays():
    stub = ast.parse(Path(sm.__file__).with_name("__init__.pyi").read_text())
    functions = [node for node in stub.body if isinstance(node, ast.FunctionDef)]
    reads = {f.name for f in functions if "ArrayLike" in ast.unparse(f.args)}
    assert reads == CALLS.keys()


class Subclass(np.ndarray):
    pass


class Exporter:
    """An object of another package that NumPy can read."""

    def __init__(self, array):
        self.array = array

    def __array__(self, dtype=None, copy=None):
        return self.array if dtype is None else self.array.astype(dtype)


def strided(array):
    spread = np.zeros([2 * length for length in array.shape], array.dtype)
    view = spread[(slice(None, None, 2),) * array.ndim]
    view[...] = array
    return view


def flipped(array):
    flip = (slice(None, None, -1),) * array.ndim
    return array[flip].copy()[flip]


def unaligned(array):
    memory = bytearray(b"\0" + array.tobytes())
    return np.frombuffer(memory, array.dtype, offset=1).reshape(array.shape)


def read_only(array):
    copy = array.copy()
    copy.flags.writeable = False
    return copy


KINDS = {
    "strided": strided,
    "flipped": flipped,
    "Fortran order": np.asfortranarray,
    "unaligned": unaligned,
    "other byte order": lambda array: array.astype(array.dtype.newbyteorder()),
    "read-only": read_only,
    "subclass": lambda array: array.copy().view(Subclass),
    "masked array without a mask": lambda array: np.ma.masked_array(array.copy()),
    "objects": lambda array: array.astype(object),
    "list": lambda array: array.tolist(),
    "exporter": lambda array: Exporter(array.copy()),
}


@pytest.mark.parametrize("name", CALLS)
def test_the_kind_of_an_array_changes_no_bit(name):
    originals = [np.copy(argument) for argument in CALLS[name]]
    expected = call(name)
    for place, parameter, argument in arrays(name):
        for kind, change in KINDS.items():
            changed = change(argument)
            before = np.array(changed).tobytes()
            assert same(call(name, [(place, changed)]), expected), (parameter, kind)
            assert np.array(changed).tobytes() == before, (parameter, kind)
    assert all(map(np.array_equal, CALLS[name], originals))


def with_none(array):
    objects = array.astype(object)
    objects.flat[0] = None
    return objects


def with_a_mask(array):
    return np.ma.masked_array(array, mask=np.arange(array.size).reshape(array.shape) == 1)


REFUSED = {
    "complex": lambda array: array.astype(complex),
    "text": lambda array: array.astype(str),
    "bytes": lambda array: array.astype(str).astype(bytes),
    "dates": lambda array: array.astype(np.int64).astype("datetime64[s]"),
    "times": lambda array: array.astype(np.int64).astype("timedelta64[s]"),
    "None": with_none,
    "masked": with_a_mask,
    "dictionary": lambda array: {"values": array},
}


@pytest.mark.parametrize("name", CALLS)
def test_elements_that_are_no_numbers_are_refused(name):
    for place, parameter, argument in arrays(name):
        for kind, change in REFUSED.items():
            with pytest.raises((TypeError, ValueError)) as caught:
                call(name, [(place, change(argument))])
            assert re.search(about(parameter), str(caught.value)), (kind, str(caught.value))


@pytest.mark.parametrize("name", CALLS)
def test_integers_must_fit(name):
    for place, parameter, argument in arrays(name):
        if argument.dtype.kind == "f":
            continue
        limits = np.iinfo(argument.dtype)
        for value in (int(limits.min) - 1, int(limits.max) + 1, 2**200):
            objects = argument.astype(object)
            objects.flat[0] = value
            for changed in (objects, objects.tolist()):
                with pytest.raises((OverflowError, ValueError), match=about(parameter)):
                    call(name, [(place, changed)])
        with pytest.raises(TypeError, match=about(parameter)):
            call(name, [(place, argument + 0.5)])


def test_integers_in_a_list_keep_all_bits():
    # NumPy makes a float64 array from integers below and above 2**63.
    low, high = 2**53 + 1, 2**63 + 2**10 + 1
    assert sm.binary128_sum([[low, high]]) == (low, high)
    assert sm.binary128_add([[low, high]], [[0, 0]]).tolist() == [[low, high]]
    narrow = np.array([[-3, 5]], dtype=np.int8)
    assert sm.centered_crt_gemm_i64(narrow, [[2**62], [True]])[0] == -3 * 2**62 + 5
    wide = 2**62 + 1
    assert sm.centered_crt_gemm_i64([[wide]], [[wide]])[0] == wide * wide


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float16, np.longdouble, np.int8, np.uint64, np.longlong, bool]
)
def test_numbers_of_other_dtypes_keep_their_values(dtype):
    numbers = np.array([[0, 1], [1, 1]], dtype=dtype)
    assert sm.sum2(numbers) == 3.0
    assert sm.dot2(numbers, [2.0, 3.0, 4.0, 5.0]) == 12.0
    assert sm.gemm_dot2(numbers, numbers).tolist() == [[1.0, 1.0], [1.0, 2.0]]
    assert sm.exp_certified_slice(numbers)[0].tolist() == [1.0, sm.exp_certified(1.0)]


def test_bfloat16_arrays_are_read_as_bfloat16():
    bfloat16 = pytest.importorskip("ml_dtypes").bfloat16
    numbers = np.array([[1.0, 2.5], [-3.0, 0.5]], dtype=bfloat16)
    assert sm.sum_bf16(numbers) == sm.repro_sum_bf16(numbers) == 1.0
    assert sm.dot_bf16(numbers, numbers.astype(object)[::-1].astype(bfloat16)) == -3.5
    assert sm.gemm_bf16(numbers, numbers).tolist() == [[-6.5, 3.75], [-4.5, -7.25]]
    assert sm.sum2(numbers) == 1.0


def test_objects_that_convert_to_floats_are_numbers():
    numbers = [Fraction(1, 2), 1, True, np.float32(0.25), 2**70]
    assert sm.sum2(numbers) == 2.75 + 2.0**70
    assert sm.exp_certified(Fraction(0)) == 1.0
    with pytest.raises(OverflowError, match="values"):
        sm.sum2([10**400, Fraction(1, 2)])
    for text in ("1.0", b"1.0"):
        with pytest.raises(TypeError, match=about("x")):
            sm.exp_certified(text)


# These calls stay valid without the last element along one axis of one argument.
STILL_VALID = {
    *((name, 0, 0) for name in MATRICES if "gemm" in name or "gemv" in name),
    *((name, 1, 1) for name in MATRICES if "gemm" in name),
    ("subspace_angles_rad", 0, 1),
    ("subspace_angles_rad", 1, 1),
    ("sym_gev_b_orthonormalize", 1, 1),
    ("spd_solve_refine", 1, 1),
    ("repro_dot_rows_broadcast", 0, 0),
    ("weiszfeld_geometric_median_certified", 0, 1),
} - {("gemm_exact_residual", 0, 0), ("gemm_exact_residual", 1, 1)}


@pytest.mark.parametrize("name", [name for name in CALLS if len(arrays(name)) > 1])
def test_shapes_that_do_not_match_are_refused(name):
    names = "|".join(parameter for _, parameter, _ in arrays(name))
    for place, _, argument in arrays(name):
        for axis in range(argument.ndim):
            shorter = np.delete(argument, -1, axis)
            if (name, place, axis) in STILL_VALID:
                call(name, [(place, shorter)])
                continue
            with pytest.raises(ValueError, match=about(f"({names})")):
                call(name, [(place, shorter)])


@pytest.mark.parametrize("name", MATRICES)
def test_a_matrix_has_two_axes(name):
    for place, parameter, argument in arrays(name):
        if argument.ndim == 2:
            for changed in (argument[None], argument[0], argument[0, 0]):
                with pytest.raises(ValueError, match=about(parameter)):
                    call(name, [(place, changed)])


TWO_OUT = {
    "sincos_certified_slice",
    "sincospi_certified_slice",
    "sinhcosh_certified_slice",
}

ONE_OUT = {
    name: call(name)
    for name in CALLS
    if "out" in inspect.signature(getattr(sm, name)).parameters and name not in TWO_OUT
}


def fill(shape, dtype):
    """An array with elements that must not have an influence on a result."""
    return np.full(shape, np.nan if dtype.kind == "f" else 2**64 - 1, dtype)


def test_each_function_whose_result_is_one_array_has_out():
    results = {name for name in CALLS if isinstance(call(name), np.ndarray)}
    assert results == ONE_OUT.keys() | {"goal_cert_unfinished_queries", "subspace_angles_rad"}


@pytest.mark.parametrize("name", ONE_OUT)
@pytest.mark.parametrize("change", [np.copy, strided, np.asfortranarray, unaligned])
def test_out_receives_the_result(name, change):
    expected = ONE_OUT[name]
    out = change(fill(expected.shape, expected.dtype))
    assert call(name, out=out) is out
    assert same(np.array(out), expected)


@pytest.mark.parametrize("name", ONE_OUT)
def test_out_can_share_memory_with_an_argument(name):
    expected = ONE_OUT[name]
    for place, parameter, argument in arrays(name):
        if argument.dtype != expected.dtype:
            continue
        memory = fill(1 + argument.size + expected.size, expected.dtype)
        shared = memory[1 : 1 + argument.size].reshape(argument.shape)
        for start in (0, 1, 2, argument.size, 1 + argument.size):
            shared[...] = argument
            out = memory[start : start + expected.size].reshape(expected.shape)
            assert call(name, [(place, shared)], out=out) is out
            assert same(out.copy(), expected), (parameter, start)


@pytest.mark.parametrize("name", ONE_OUT)
def test_an_unsuitable_out_is_refused(name):
    expected = ONE_OUT[name]
    for out, error, message in [
        (read_only(expected), ValueError, "is read-only"),
        (np.empty((*expected.shape, 1), expected.dtype), ValueError, "must have the shape"),
        (expected.astype(np.float32), TypeError, "must have the dtype"),
        (expected.astype(expected.dtype.newbyteorder()), TypeError, "must have the dtype"),
        (expected.tolist(), TypeError, "must be a NumPy array"),
    ]:
        with pytest.raises(error, match=f"^out {message}"):
            call(name, out=out)


@pytest.mark.parametrize("name", sorted(TWO_OUT))
def test_out_for_two_results(name):
    function = getattr(sm, name)
    sines, cosines = function(XS)
    out = np.empty((3, 4)), strided(np.empty((3, 4)))
    result = function(XS, out=out)
    assert result[0] is out[0] and result[1] is out[1]
    assert same(tuple(map(np.array, out)), (sines, cosines))
    # The second result is written last where the two share memory, also with the argument.
    memory = np.empty(20)
    first, second = memory[:12].reshape(3, 4), memory[8:].reshape(3, 4)
    for argument, places in [(XS, (first, second)), (first, (first, first))]:
        argument[...] = XS.copy()
        function(argument, out=places)
        assert same(places[1].copy(), cosines)
    for out in (sines, (sines,), (sines, cosines, sines), (sines, None)):
        with pytest.raises((TypeError, ValueError), match=about("out")):
            function(XS, out=out)


@pytest.mark.parametrize(
    "name", [name for name in MATRICES if re.match("gemm_exact|exact_gemm|goal|sym|og|spd", name)]
)
def test_an_error_names_the_argument_that_is_not_finite(name):
    for place, parameter, argument in arrays(name):
        for value in (np.nan, np.inf):
            broken = argument.copy()
            broken.flat[0] = value
            out = {"out": np.full(ONE_OUT[name].shape, 7.0)} if name in ONE_OUT else {}
            with pytest.raises(ValueError, match=rf"\b{parameter} has a NaN or an infinity$"):
                call(name, [(place, broken)], **out)
            assert all((array == 7.0).all() for array in out.values())


@pytest.mark.parametrize("name", [name for name in CALLS if "_slice" in name])
@pytest.mark.parametrize("shape", [(), (0,), (3, 0), (1,), (1, 1, 1)])
def test_a_slice_keeps_every_shape(name, shape):
    result = getattr(sm, name)(*(np.full(shape, 0.5) for _ in CALLS[name]))
    for array in result if isinstance(result, tuple) else (result,):
        assert (type(array), array.dtype, array.shape) == (np.ndarray, np.float64, shape)


def test_arrays_without_elements():
    none, bits = np.zeros((0, 3)), np.zeros((0, 3), np.uint16)
    words = np.zeros((0, 2), np.uint64)
    for name in ("sum2", "sum_k", "exact_sum", "repro_sum", "fast_acc_sum", "fab_sum"):
        assert getattr(sm, name)(none) == 0.0
    for name in ("dot2", "dot2_dekker", "dot_k", "exact_dot", "repro_dot"):
        assert getattr(sm, name)(none, none) == 0.0
    assert sm.exact_sum_sign([]) == 0
    assert sm.one_minus_sum([]) == 1.0
    assert sm.log_sum_exp_certified([]) == -np.inf
    assert sm.welford_stats([])[0] == 0
    assert sm.blue_norm2(none) == 0.0
    assert sm.blue_norm2_rows(none).shape == (0,)
    assert sm.blue_norm2_rows(none.T).tolist() == [0.0] * 3
    assert sm.binary128_sum(words) == sm.binary128_dot(words, words) == (0, 0)
    assert sm.binary128_add(words, words).shape == (0, 2)
    # A product over nothing is a matrix of zeros.
    zeros = [[0] * 3] * 3
    for name in ("gemm_dot2", "gemm_f16", "gemm_bf16", "exact_gemm"):
        inner = bits if name == "gemm_bf16" else none
        product = getattr(sm, name)
        assert product(inner.T, inner).tolist() == zeros
        assert product(inner.T, inner, out=np.full((3, 3), np.nan)).tolist() == zeros
        assert product(inner, inner.T).shape == (0, 0)
    assert sm.gemv_dot2(none.T, []).tolist() == [0.0] * 3
    assert sm.gemm_exact_residual(none.T, none, np.eye(3)).tolist() == np.eye(3).tolist()
    assert [part.tolist() for part in sm.ozaki2_gemm(none.T, none)] == [zeros, zeros]
    assert sm.centered_crt_gemm_i64(bits.T, bits)[0].tolist() == zeros
    for name in ("gram_upper_u64", "gram_upper_f64_simd", "gram_upper_ozaki_ii"):
        gram, sums = getattr(sm, name)(bits)
        assert gram.tolist() == zeros and sums.tolist() == [0] * 3
    assert sm.mgs2_reorthogonalize(none)[1] == 0
    assert sm.spd_solve_refine(np.zeros((0, 0)), [])[0].shape == (0,)


def test_a_result_that_is_too_large_is_an_error():
    # No machine has the memory for the result, a matrix with this number of rows and of columns.
    n = 2**24 if np.intp(0).nbytes == 8 else 2**15
    tall, bits = np.zeros((n, 0)), np.zeros((n, 0), np.uint16)
    for name in ("gemm_dot2", "gemm_f16", "exact_gemm", "ozaki2_gemm"):
        with pytest.raises((MemoryError, ValueError)):
            getattr(sm, name)(tall, tall.T)
    for name in ("gemm_bf16", "centered_crt_gemm_i64"):
        with pytest.raises((MemoryError, ValueError)):
            getattr(sm, name)(bits, bits.T)
    for name in ("gram_upper_u64", "gram_upper_f64_simd", "gram_upper_ozaki_ii"):
        with pytest.raises((MemoryError, ValueError)):
            getattr(sm, name)(bits.T)


@pytest.mark.parametrize(
    ("name", "option"),
    [
        ("sum_k", "k"),
        ("fab_sum", "block_size"),
        ("ruiz_equilibrate", "max_iters"),
        ("spd_solve_refine", "max_iters"),
        ("binary128_sum", "threads"),
        ("binary128_sum", "accumulate"),
    ],
)
def test_a_count_is_a_natural_number(name, option):
    function, arguments = getattr(sm, name), [array for _, _, array in arrays(name)]
    for wrong, error in [(-1, ValueError), (1.0, TypeError), ("1", TypeError)]:
        with pytest.raises(error, match=about(option)):
            function(*arguments, **{option: wrong})


@pytest.mark.parametrize("wrong", [-1.0, np.nan, np.inf])
def test_a_tolerance_is_finite_and_not_negative(wrong):
    for name in MATRICES:
        if name.endswith(("_refine", "_block2")):
            option = "tau_mu" if name.startswith("goal") else "tol"
            place = list(inspect.signature(getattr(sm, name)).parameters).index(option)
            arguments = [*CALLS[name], 4, 1e-13][: place + 1]
            with pytest.raises(ValueError, match=about(option)):
                getattr(sm, name)(*arguments[:place], wrong, *CALLS[name][place + 1 :])
    with pytest.raises(ValueError, match=about("beta")):
        sm.dispatcher_set_policy("bayesian_lcb", beta=wrong)


def test_a_name_must_be_known():
    for option, function in [
        ("backend", lambda: sm.exact_gemm(LEFT, RIGHT, "nope")),
        ("mode", lambda: sm.centered_crt_gemm_i64(*INTEGERS, "nope")),
        ("policy", lambda: sm.dispatcher_set_policy("nope")),
        ("accumulate", lambda: sm.binary128_sum(WORDS, accumulate=3)),
    ]:
        with pytest.raises(ValueError, match=f"^{option} must be "):
            function()

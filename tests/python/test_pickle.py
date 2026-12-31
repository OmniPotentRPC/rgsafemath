# MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

"""Functions and objects on their way to another process."""

import copy
import multiprocessing
import pickle

import numpy as np
import pytest

import rgsafemath as sm

PROTOCOLS = range(pickle.HIGHEST_PROTOCOL + 1)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_a_name_is_enough_for_a_function(protocol):
    for name in sm.__all__:
        thing = getattr(sm, name)
        if callable(thing):
            assert pickle.loads(pickle.dumps(thing, protocol)) is thing


def test_a_copy_of_an_ordered_sum_goes_its_own_way():
    state = sm.OrderedF64(7, 3)
    state.push(1, 2.0)
    copies = [copy.copy(state), copy.deepcopy(state)]
    copies += [pickle.loads(pickle.dumps(state, protocol)) for protocol in PROTOCOLS]
    for other in copies:
        assert type(other) is sm.OrderedF64
        assert other.to_wire() == state.to_wire()
        other.push(0, 1.0)
        other.push(2, 3.0)
        assert other.finish() == 6.0
    assert state.block_count() == 1


def part(first, values):
    state = sm.OrderedF64(1, 4000)
    state.push_span_bits(first, values.view(np.uint64))
    return state


def test_a_process_that_starts_anew_computes_the_same_bits():
    values = np.random.default_rng(4).standard_normal(4000)
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        assert pool.map(sm.repro_sum, values.reshape(4, 1000)) == [
            sm.repro_sum(row) for row in values.reshape(4, 1000)
        ]
        left, right = pool.starmap(part, [(0, values[:1500]), (1500, values[1500:])])
    left.merge(right)
    assert left.finish_bits() == part(0, values).finish_bits()

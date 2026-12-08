"""Run real published rules unchanged and compare with eager NumPy."""

import runpy
from importlib.metadata import distribution

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shape_extensions import dsl


@pytest.fixture(scope="module")
def rules():
    stubs = distribution("pyrefly-numpy-stubs")
    (rule_file,) = (path for path in stubs.files if path.name == "_shapes.pyi")
    return runpy.run_path(str(stubs.locate_file(rule_file)))


@pytest.mark.parametrize("axis", [None, 0, -1, ()])
@pytest.mark.parametrize("keepdims", [False, True])
def test_upstream_reduce_shape(rules, axis, keepdims):
    shape = (2, 0, 4)
    assert (
        rules["reduce_shape"](shape, axis, keepdims)
        == np.sum(np.zeros(shape), axis=axis, keepdims=keepdims).shape
    )


@given(st.integers(0, 5), st.integers(0, 4), st.integers(0, 3))
def test_upstream_repeat_shape(rules, rows, cols, repeats):
    shape = (rows, cols)
    assert (
        rules["repeat_shape"](shape, repeats, -1)
        == np.repeat(np.zeros(shape), repeats, axis=-1).shape
    )


def test_upstream_reshape_shape(rules):
    assert (
        rules["reshape_shape"]((2, 3, 4), (-1, 4))
        == np.zeros((2, 3, 4)).reshape(-1, 4).shape
    )
    with pytest.raises(dsl.InvalidShape):
        rules["reshape_shape"]((2, 3, 4), (-1, 5))


def test_upstream_matmul_shape(rules):
    left, right = (2, 1, 3, 4), (1, 7, 4, 5)
    assert (
        rules["matmul_shape"](left, right) == (np.zeros(left) @ np.zeros(right)).shape
    )
    with pytest.raises(dsl.InvalidShape):
        rules["matmul_shape"](left, (3, 2))


def test_data_dependent_upstream_rule_is_indeterminate(rules):
    with pytest.raises(dsl.IndeterminateShape):
        rules["compress_shape"]((2, 3), 0)

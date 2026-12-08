from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from shape_extensions import IntTuple, IntVar, dsl, shape_transform

from runtime_shapes import ContractError, ShapeError, check_shapes, example_kwargs


def test_closed_shape_enforces_dtype_and_shape_before_call():
    calls = []

    @check_shapes
    def closed(x: np.ndarray[[2, 3], np.dtype[np.float32]]) -> None:
        calls.append(x.shape)

    with pytest.raises(ShapeError, match=r"x: expected shape \(2, 3\), got \(3, 2\)"):
        closed(np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(ShapeError, match=r"x: expected dtype float32, got float64"):
        closed(np.zeros((2, 3), dtype=np.float64))
    with pytest.raises(ShapeError, match="expected numpy.ndarray"):
        closed([[1, 2, 3], [4, 5, 6]])
    assert not calls
    closed(np.zeros((2, 3), dtype=np.float32))
    assert calls == [(2, 3)]


def test_named_packs_and_wildcards_are_independent_and_call_local():
    @check_shapes
    def take[Batch: IntTuple](
        x: np.ndarray[[2, *Batch, Any]],
        y: np.ndarray[[*Batch, Any]],
    ) -> np.ndarray[Batch]:
        return np.zeros(y.shape[:-1])

    assert take(np.zeros((2, 3, 4, 5)), np.zeros((3, 4, 6))).shape == (3, 4)
    assert take(np.zeros((2, 5)), np.zeros(6)).shape == ()
    with pytest.raises(ShapeError, match=r"y: dimension Batch was \(3,\), got \(4,\)"):
        take(np.zeros((2, 3, 5)), np.zeros((4, 6)))
    assert take(**example_kwargs(take, sizes={"Batch": (4, 3)})).shape == (4, 3)


def test_derived_input_can_refer_to_a_dimension_captured_later():
    @check_shapes
    def f[N: IntVar](
        double: np.ndarray[[N * 2]],
        original: np.ndarray[[N]],
    ) -> np.ndarray[[N + 1]]:
        return np.zeros((len(original) + 1,))

    assert f(np.zeros(8), original=np.zeros(4)).shape == (5,)
    with pytest.raises(ShapeError, match=r"double: expected shape \(8,\), got \(6,\)"):
        f(double=np.zeros(6), original=np.zeros(4))
    assert f(**example_kwargs(f, sizes={"N": 7})).shape == (8,)
    with pytest.raises(ContractError, match="unknown input shape parameter"):
        example_kwargs(f, sizes={"NN": 7})


def test_transform_computes_expected_return_even_if_result_shape_is_wrong():
    @check_shapes
    def broken[Shape: IntTuple](x: np.ndarray[Shape]) -> np.ndarray[_drop_first(Shape)]:
        return np.zeros(x.shape)

    with pytest.raises(
        ShapeError, match=r"return: expected shape \(2,\), got \(3, 2\)"
    ):
        broken(np.ones((3, 2)))
    with pytest.raises(ShapeError, match="return: .*requires rank"):
        broken(np.array(1))


@shape_transform
def _drop_first(shape: IntTuple) -> IntTuple:
    if not shape:
        return dsl.Invalid("requires rank >= 1")
    return shape[1:]


def unexpected():
    pytest.fail("the annotation evaluator must not call arbitrary functions")


def test_unsupported_annotations_fail_loudly_and_do_not_execute_calls():
    with pytest.raises(ContractError, match="unsupported shape expression"):

        @check_shapes
        def f(x: np.ndarray[[2]]) -> np.ndarray[unexpected()]:
            return x

    with pytest.raises(ContractError, match="direct parameter or return"):

        @check_shapes
        def g(x: np.ndarray[[2]] | None) -> None:
            pass


def test_default_and_keyword_only_validation():
    @check_shapes
    def f(*, x: np.ndarray[[1]] = np.ones(1)) -> np.ndarray[[1]]:
        return x

    assert f().shape == (1,)
    with pytest.raises(ShapeError, match="x: expected shape"):
        f(x=np.zeros(2))
    samples = example_kwargs(f, seed=42)
    np.testing.assert_array_equal(samples["x"], example_kwargs(f, seed=42)["x"])

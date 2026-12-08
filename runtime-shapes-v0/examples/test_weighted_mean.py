from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from runtime_shapes import ShapeError, example_kwargs, kwargs_strategy

from .dsl_flatten import flatten
from .weighted_mean import weighted_mean


@pytest.mark.parametrize("shape", [(1, 1), (5, 1), (7, 3), (4, 0)])
def test_weighted_mean_against_reference(shape):
    samples, features = shape
    inputs = example_kwargs(
        weighted_mean, sizes={"Samples": samples, "Features": features}
    )
    expected = np.array(
        [
            sum(
                row[i] * w
                for row, w in zip(inputs["samples"], inputs["weights"], strict=True)
            )
            / sum(inputs["weights"])
            for i in range(features)
        ]
    )
    np.testing.assert_allclose(weighted_mean(**inputs), expected)


@given(kwargs_strategy(weighted_mean, elements={"weights": st.floats(0.25, 1.0)}))
def test_weighted_mean_is_translation_equivariant(inputs):
    # Hypothesis owns values and shrinking; the signature owns rank and alignment.
    original = weighted_mean(**inputs)
    shifted = weighted_mean(inputs["samples"] + 2, inputs["weights"])
    np.testing.assert_allclose(shifted, original + 2)


def test_runtime_check_rejects_misaligned_samples():
    with pytest.raises(ShapeError, match=r"weights: dimension Samples was 4, got 3"):
        weighted_mean(np.ones((4, 2)), np.ones(3))


def test_shape_rule_used_to_check_a_real_return_value():
    inputs = example_kwargs(flatten, sizes={"Shape": (2, 3, 4)})
    assert flatten(**inputs).shape == (24,)

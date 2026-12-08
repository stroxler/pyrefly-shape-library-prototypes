from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from shape_extensions import Int, IntVar

from runtime_shapes import ShapeError, bind_shape_fields, check_init, check_method


@dataclass(frozen=True)
class Dataset[Samples: IntVar, Features: IntVar]:
    x: np.ndarray[[Samples, Features]]
    weights: np.ndarray[[Samples]]

    def __post_init__(self):
        bind_shape_fields(self)

    @check_method
    def project(self, direction: np.ndarray[[Features]]) -> np.ndarray[[Samples]]:
        return self.x @ direction


def test_dataclass_checks_fields_and_reuses_their_tags():
    with pytest.raises(ShapeError, match="weights: dimension Samples was 3, got 2"):
        Dataset(np.ones((3, 4)), np.ones(2))
    dataset = Dataset(np.ones((3, 4)), np.ones(3))
    assert dataset.project(np.ones(4)).shape == (3,)
    with pytest.raises(ShapeError, match="direction: dimension Features was 4, got 3"):
        dataset.project(np.ones(3))


class Projector[In: IntVar, Out: IntVar]:
    @check_init
    def __init__(self, in_features: Int[In], out_features: Int[Out]) -> None:
        self.weight = np.ones((in_features, out_features))

    @check_method
    def forward[Batch: IntVar](
        self, x: np.ndarray[[Batch, In]]
    ) -> np.ndarray[[Batch, Out]]:
        return x @ self.weight


def test_constructor_tags_are_per_instance_and_batch_is_per_call():
    first, second = Projector(2, 3), Projector(4, 5)
    assert first.forward(np.ones((8, 2))).shape == (8, 3)
    assert first.forward(np.ones((1, 2))).shape == (1, 3)
    assert second.forward(np.ones((8, 4))).shape == (8, 5)
    with pytest.raises(ShapeError, match="x: dimension In was 2, got 4"):
        first.forward(np.ones((8, 4)))
    with pytest.raises(
        ShapeError, match="in_features: expected a non-negative integer"
    ):
        Projector(-1, 2)


def test_inherited_constructor_and_method_keep_the_declaring_class_scope():
    class Subclass(Projector):
        pass

    assert Subclass(2, 3).forward(np.ones((1, 2))).shape == (1, 3)

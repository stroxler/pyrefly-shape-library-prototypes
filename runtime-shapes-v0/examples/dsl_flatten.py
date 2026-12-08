"""A shape transform can also compute the expected result at runtime."""

from __future__ import annotations

import numpy as np
from shape_extensions import IntTuple, dsl, shape_transform

from runtime_shapes import check_shapes


@shape_transform
def flatten_shape(shape: IntTuple) -> IntTuple:
    return dsl.IntTuple((dsl.prod(shape),))


@check_shapes
def flatten[Shape: IntTuple](
    samples: np.ndarray[Shape, np.dtype[np.float64]],
) -> np.ndarray[flatten_shape(Shape), np.dtype[np.float64]]:
    # NumPy's ravel stub loses the relationship to the input's element count.
    return samples.ravel()  # pyrefly: ignore [bad-return]

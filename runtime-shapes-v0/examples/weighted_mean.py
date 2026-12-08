"""One function signature for static analysis, runtime checks, and test inputs."""

from __future__ import annotations

import numpy as np
from shape_extensions import IntTuple, IntVar, dsl, shape_transform

from runtime_shapes import check_shapes


@check_shapes
def weighted_mean[Samples: IntVar, Features: IntVar](
    samples: np.ndarray[[Samples, Features], np.dtype[np.float64]],
    weights: np.ndarray[[Samples], np.dtype[np.float64]],
) -> np.ndarray[[Features], np.dtype[np.float64]]:
    """Average each feature using nonnegative, not-all-zero sample weights."""
    return np.average(samples, axis=0, weights=weights)


@shape_transform
def flatten_shape(shape: IntTuple) -> IntTuple:
    return dsl.IntTuple((dsl.prod(shape),))


@check_shapes
def flatten[Shape: IntTuple](
    samples: np.ndarray[Shape, np.dtype[np.float64]],
) -> np.ndarray[flatten_shape(Shape), np.dtype[np.float64]]:
    # NumPy's ravel stub loses the relationship to the input's element count.
    return samples.ravel()  # pyrefly: ignore [bad-return]

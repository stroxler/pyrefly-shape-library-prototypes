"""Check that the runtime decorator preserves the native shape signature."""

from typing import assert_type

import numpy as np

from .weighted_mean import flatten, weighted_mean


def static_only() -> None:
    samples = np.ones((4, 3), dtype=np.float64)
    weights = np.ones((4,), dtype=np.float64)
    assert_type(weighted_mean(samples, weights), np.ndarray[[3], np.dtype[np.float64]])
    assert_type(flatten(samples), np.ndarray[[12], np.dtype[np.float64]])
    # An incompatible sample axis should still be rejected after decoration.
    weighted_mean(samples, np.ones((3,), dtype=np.float64))  # pyrefly: ignore [bad-argument-type]

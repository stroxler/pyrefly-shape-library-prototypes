"""Pydantic parses a JSON request; the native annotations express alignment."""

from __future__ import annotations

import numpy as np
from shape_extensions import IntVar

from runtime_shapes.pydantic import ShapeModel

from .weighted_mean import weighted_mean


class WeightedDataset[Samples: IntVar, Features: IntVar](ShapeModel):
    samples: np.ndarray[[Samples, Features], np.dtype[np.float64]]
    weights: np.ndarray[[Samples], np.dtype[np.float64]]


def summarize[Samples: IntVar, Features: IntVar](
    dataset: WeightedDataset[Samples, Features],
) -> np.ndarray[[Features], np.dtype[np.float64]]:
    return weighted_mean(dataset.samples, dataset.weights)
